import numpy as np
import torch

"""
Attribute-conditioned layout gan for automatic graphic design, Li+, 2020, IEEE Transactions on Visualization and Computer Graphics.
"""

def compute_alignment(bbox, mask):
    # Attribute-conditioned Layout GAN
    # 3.6.4 Alignment Loss

    # bbox: [batch_size, #bbox, 4]
    # mask: [batch_size, #bbox]

    bbox = bbox.permute(2, 0, 1)
    xl, yt, xr, yb = bbox
    xc = (xr + xl) / 2
    yc = (yt + yb) / 2
    X = torch.stack([xl, xc, xr, yt, yc, yb], dim=1)

    X = X.unsqueeze(-1) - X.unsqueeze(-2)
    idx = torch.arange(X.size(2), device=X.device)
    X[:, :, idx, idx] = 1.0
    X = X.abs().permute(0, 2, 1, 3)
    X[~mask] = 1.0
    X = X.min(-1).values.min(-1).values
    X.masked_fill_(X.eq(1.0), 0.0)

    X = -torch.log(1 - X)
    score = torch.from_numpy(np.nan_to_num((X.sum(-1) / mask.float().sum(-1)))).numpy()
    return (score).mean().item()

def eval_alignment(bboxes: list) -> float:
    """
    Evaluate the alignment metrics between predicted and gold layout bboxes and labels.

    Args:
        bboxes (list[tuple[float, float, float, float]]): List of bounding boxes.

    Returns:
        float: The average alignment score.
    """
    alignments = []
    # convert list -> list[tensor]
    bboxes_list = [torch.tensor(bboxes, dtype=torch.float32) for bboxes in bboxes]
    for bs in bboxes_list:
        pred_mask = torch.ones_like(bs[:, 0], dtype=torch.bool)
        try:
            alignment = compute_alignment(bbox=bs.unsqueeze(0), mask=pred_mask.unsqueeze(0))
        except Exception as e:
            print(f"Warning: Exception {e} occurred during alignment computation. Setting alignment to 0.")
            alignment = 0.0
        alignments.append(alignment)
    return np.mean(alignments)
