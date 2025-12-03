import datetime
import os
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

from paper2layout.trainer import EncoderTrainer


def seed_everything(seed: int):
    """Set random seed for reproducibility."""
    import os
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

@hydra.main(version_base=None, config_path="../../config", config_name="contrastive")
def main(cfg: DictConfig):
    # detect torchrun
    is_ddp = False
    world_size = 1
    if "LOCAL_RANK" in os.environ:
        world_size = int(os.environ["WORLD_SIZE"])
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(
            backend="nccl",
            world_size=world_size,
            rank=rank,
        )
        is_ddp = True

    seed_everything(cfg.seed)
    if cfg.batch_size is not None:
        assert cfg.total_batch_size == world_size * cfg.batch_size, "Total batch size must be divisible by accumulation steps."
    else:
        cfg.batch_size = cfg.total_batch_size // world_size

    train_dataset = hydra.utils.instantiate(cfg.dataloader.train.dataset)
    train_sampler = hydra.utils.instantiate(cfg.dataloader.train.sampler, dataset=train_dataset) if is_ddp else None
    train_dataloader = hydra.utils.instantiate(cfg.dataloader.train, dataset=train_dataset, sampler=train_sampler)

    dev_dataset = hydra.utils.instantiate(cfg.dataloader.dev.dataset)
    dev_dataloader = hydra.utils.instantiate(cfg.dataloader.dev, dataset=dev_dataset)

    test_dataset = hydra.utils.instantiate(cfg.dataloader.test.dataset)
    test_dataloader = hydra.utils.instantiate(cfg.dataloader.test, dataset=test_dataset)

    model = hydra.utils.instantiate(cfg.model)

    total_steps = cfg.epochs * len(train_dataloader)
    output_dir = Path(cfg.output_root) / cfg.exp_name / f"{datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}"

    trainer = EncoderTrainer(
        cfg=cfg,
        model=model,
        total_steps=total_steps,
        output_dir=output_dir,
        is_ddp=is_ddp,
        local_rank=local_rank if is_ddp else 0,
    )
    trainer.fit(
        train_dataloader=train_dataloader,
        dev_dataloader=dev_dataloader,
    )
    trainer.evaluate(dataloader=test_dataloader, split="test")

if __name__ == "__main__":
    main()
