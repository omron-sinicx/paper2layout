import warnings
from pathlib import Path
from typing import Optional

import torch
import wandb
from omegaconf import DictConfig

from paper2layout.losses import nt_xent_loss
from paper2layout.metrics.training import evaluate_contrastive, evaluate_recall
from paper2layout.utils.utils import print_model

from .utils import configure_optimizer, configure_scheduler

warnings.filterwarnings("ignore", category=UserWarning, module="torch.optim.lr_scheduler")

class EncoderTrainer:
    def __init__(
            self,
            cfg: DictConfig,
            model: torch.nn.Module,
            total_steps: int,
            output_dir: Path,
            is_ddp: bool = False,
            local_rank: int = 0,  # Only used if is_ddp is True
        ):
        self.cfg = cfg
        self.output_dir = output_dir
        self.is_ddp = is_ddp
        self.local_rank = local_rank

        self.device = torch.device(f"cuda:{self.local_rank}")
        self.model = model.to(self.device)
        if is_ddp:
            self.model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank],
                find_unused_parameters=True,
            )
        self.temperature = 0.07 # HACK: hardcoded temperature for NT-Xent loss

        # configure optimizer and scheduler
        self.optimizer = configure_optimizer(self.model, learning_rate=cfg.learning_rate, weight_decay=cfg.weight_decay)
        self.scheduler = configure_scheduler(self.optimizer, total_steps=total_steps)

        # configure logger
        if self.local_rank == 0:
            print_model(model)
            wandb.init(
                project="paper2layout_contrastive",
                name=cfg.exp_name,
                config={
                    "dataset_root": cfg.dataset_root,
                    "output_root": cfg.output_root,
                    "epochs": cfg.epochs,
                    "batch_size": cfg.batch_size,
                    "learning_rate": cfg.learning_rate,
                    "weight_decay": cfg.weight_decay,
                },
                dir="logs/wandb",
            )

        self.best_dev_loss = float("inf")
        self.best_model_path = self.output_dir / "best_model.pt"
        self.final_model_path = self.output_dir / "final_model.pt"

    def _log(self, metrics: dict, step: Optional[int]=None):
        if not self.is_ddp or torch.distributed.get_rank() == 0:
            if step is not None:
                wandb.log(metrics, step=step)
            else:
                wandb.log(metrics)

    def _save_model(self, path: Path):
        if not self.is_ddp or torch.distributed.get_rank() == 0:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                self.model.module.state_dict() if self.is_ddp else self.model.state_dict(),
                path
            )
            print(f"New best model saved at {path}")

    @staticmethod
    def _gather_tensor(tensor: torch.Tensor):
        if torch.distributed.is_initialized():
            # Gather tensors from all processes
            world_size = torch.distributed.get_world_size()
            gathered_tensors = [torch.zeros_like(tensor) for _ in range(world_size)]
            torch.distributed.all_gather(gathered_tensors, tensor)
            return torch.cat(gathered_tensors, dim=0)
        else:
            return tensor

    def _train_one_epoch(self, train_dataloader, epoch: int):
        self.model.train()
        if self.is_ddp and isinstance(train_dataloader.sampler, torch.utils.data.DistributedSampler):
            train_dataloader.sampler.set_epoch(epoch)

        for step, batch in enumerate(train_dataloader):
            batch["text"] = {k: v.to(self.device) for k, v in batch["text"].items() if v is not None}
            batch["image"] = {k: v.to(self.device) for k, v in batch["image"].items()}
            batch["layout"] = {k: v.to(self.device) for k, v in batch["layout"].items()}
            batch["paper"] = {k: v.to(self.device) for k, v in batch["paper"].items()}

            paper_proj_local, poster_proj_local = self.model(batch)

            # Gather tensors across all processes if using DDP
            labels = None
            if self.is_ddp:
                rank = torch.distributed.get_rank()
                B = paper_proj_local.size(0)
                paper_proj = self._gather_tensor(paper_proj_local.detach())
                poster_proj = self._gather_tensor(poster_proj_local.detach())
                labels = torch.arange(B, device=paper_proj_local.device) + B * rank
                loss1 = nt_xent_loss(x1=paper_proj_local, x2=poster_proj, temperature=self.temperature, labels=labels)
                loss2 = nt_xent_loss(x1=poster_proj_local, x2=paper_proj, temperature=self.temperature, labels=labels)
                loss = (loss1 + loss2) / 2
            else:
                loss1 = nt_xent_loss(x1=paper_proj_local, x2=poster_proj_local, temperature=self.temperature)
                loss2 = nt_xent_loss(x1=poster_proj_local, x2=paper_proj_local, temperature=self.temperature)
                loss = (loss1 + loss2) / 2

            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

            loss_value = loss.detach()
            if self.is_ddp and torch.distributed.is_initialized():
                torch.distributed.all_reduce(loss_value, op=torch.distributed.ReduceOp.SUM)
                loss_value /= torch.distributed.get_world_size()

            global_step = epoch * len(train_dataloader) + step + 1
            metrics = {
                "epoch": epoch + 1,
                "train/loss": loss_value.item(),
                "train/lr": self.optimizer.param_groups[0]["lr"],
            }
            self._log(metrics, global_step)

    @torch.no_grad()
    def evaluate(self, dataloader, split: str, global_step: Optional[int] = None):
        self.model.eval()
        loss, pos_sim, neg_sim = evaluate_contrastive(self.model, dataloader, device=self.device)
        recalls = evaluate_recall(self.model, dataloader, device=self.device)

        metrics = {
            f"{split}/{self.cfg.poster_type}_loss": loss,
            f"{split}/{self.cfg.poster_type}_pos_sim": pos_sim,
            f"{split}/{self.cfg.poster_type}_neg_sim": neg_sim,
            f"{split}/{self.cfg.poster_type}_sim_diff": pos_sim - neg_sim,
        }

        for k, v in recalls.items():
            metrics[f"{split}/{self.cfg.poster_type}_recall@{k}"] = v
        self._log(metrics, global_step)

        if split == "dev" and loss < self.best_dev_loss:
            self.best_dev_loss = loss
            self._save_model(self.best_model_path)

    def fit(self, train_dataloader, dev_dataloader):
        for epoch in range(self.cfg.epochs):

            # training step
            self._train_one_epoch(train_dataloader, epoch)

            # validation step
            global_step = (epoch + 1) * len(train_dataloader)
            self.evaluate(dev_dataloader, split="dev", global_step=global_step)

        # Save final model
        self._save_model(self.final_model_path)
