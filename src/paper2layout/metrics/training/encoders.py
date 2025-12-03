import torch

from paper2layout.losses import nt_xent_loss

RECALL_TOP_K = (1, 5, 10)

def evaluate_contrastive(model, dataloader, device: str) -> tuple[float, float, float]:
    losses = []
    pos_sims = []
    neg_sims = []

    for batch in dataloader:
        batch["text"] = {k: v.to(device) for k, v in batch["text"].items() if v is not None}
        batch["image"] = {k: v.to(device) for k, v in batch["image"].items()}
        batch["layout"] = {k: v.to(device) for k, v in batch["layout"].items()}
        batch["paper"] = {k: v.to(device) for k, v in batch["paper"].items()}

        paper_proj, poster_proj = model(batch)

        loss1 = nt_xent_loss(paper_proj, poster_proj).item()
        loss2 = nt_xent_loss(poster_proj, paper_proj).item()
        loss = (loss1 + loss2) / 2
        losses.append(loss)

        # Positive similarity
        pos_sim = torch.nn.functional.cosine_similarity(paper_proj, poster_proj, dim=1).mean().item()
        pos_sims.append(pos_sim)

        # Negative similarity (self-similarity)
        poster_proj_neg = torch.roll(poster_proj, shifts=1, dims=0) # Shift to create a negative sample
        neg_sim = torch.nn.functional.cosine_similarity(paper_proj, poster_proj_neg, dim=1).mean().item()
        neg_sims.append(neg_sim)

    return sum(losses) / len(losses), sum(pos_sims) / len(pos_sims), sum(neg_sims) / len(neg_sims)

def evaluate_recall(model, dataloader, device: str, top_k=RECALL_TOP_K) -> dict[str, float]:

    paper_embeds = []
    poster_embeds = []

    # 1. Encode all paper and poster images
    for batch in dataloader:
        batch["text"] = {k: v.to(device) for k, v in batch["text"].items() if v is not None}
        batch["image"] = {k: v.to(device) for k, v in batch["image"].items()}
        batch["layout"] = {k: v.to(device) for k, v in batch["layout"].items()}
        batch["paper"] = {k: v.to(device) for k, v in batch["paper"].items()}

        paper_proj, poster_proj = model(batch)

        paper_embeds.append(paper_proj)
        poster_embeds.append(poster_proj)

    paper_embeds = torch.cat(paper_embeds, dim=0)     # (N, D)
    poster_embeds = torch.cat(poster_embeds, dim=0)   # (N, D)

    # 2. Calculate cosine similarity and ranking
    paper_embeds = torch.nn.functional.normalize(paper_embeds, dim=1, p=2)
    poster_embeds = torch.nn.functional.normalize(poster_embeds, dim=1, p=2)

    sim_matrix = paper_embeds @ poster_embeds.T  # (N, N)
    target = torch.arange(sim_matrix.size(0), device=sim_matrix.device)

    recalls = {}
    for k in top_k:
        _, indices = sim_matrix.topk(k, dim=1)  # (N, k)
        correct = (indices == target.unsqueeze(1)).any(dim=1).float()
        recalls[k] = correct.mean().item()

    return recalls
