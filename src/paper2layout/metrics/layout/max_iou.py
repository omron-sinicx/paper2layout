from collections import Counter

import numpy as np
import torch

"""
Constrained Graphic Layout Generation via Latent Optimization, Kikuchi+, 2021, ACM Multimedia.
LayoutPrompter: Awaken the Design Ability of Large Language Models, Lin+, 2023, NeurIPS.
NOTE: Fixed `bbox_similarity` to compute IoU correctly.
"""

def labels_similarity(labels_1, labels_2):
    def _intersection(labels_1, labels_2):
        cnt = 0
        x = Counter(labels_1)
        y = Counter(labels_2)
        for k in x:
            if k in y:
                cnt += 2 * min(x[k], y[k])
        return cnt

    def _union(labels_1, labels_2):
        return len(labels_1) + len(labels_2)

    if isinstance(labels_1, torch.Tensor):
        labels_1 = labels_1.tolist()
    if isinstance(labels_2, torch.Tensor):
        labels_2 = labels_2.tolist()
    return _intersection(labels_1, labels_2) / _union(labels_1, labels_2)

def bboxes_similarity(labels_1, bboxes_1, labels_2, bboxes_2):
    M, N = bboxes_1.size(0), bboxes_2.size(0)
    if M == 0 or N == 0:
        return 0.0

    # compute iou
    area1 = (bboxes_1[:, 2] - bboxes_1[:, 0]) * (bboxes_1[:, 3] - bboxes_1[:, 1])
    area2 = (bboxes_2[:, 2] - bboxes_2[:, 0]) * (bboxes_2[:, 3] - bboxes_2[:, 1])

    lt = torch.max(bboxes_1[:, None, :2], bboxes_2[:, :2])  # left - top
    rb = torch.min(bboxes_1[:, None, 2:], bboxes_2[:, 2:])  # right - bottom
    wh = (rb - lt).clamp(min=0)                             # width - height
    intersection = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - intersection + 1e-6
    iou = intersection / union

    mask = labels_1.unsqueeze(-1) == labels_2.unsqueeze(0)
    if mask.sum() == 0:
        return 0.0

    iou = iou * mask
    best_iou, _ = iou.max(dim=1)
    return best_iou.mean().item()

def labels_bboxes_similarity(
    labels_1, bboxes_1, labels_2, bboxes_2, labels_weight, bboxes_weight
):
    labels_sim = labels_similarity(labels_1, labels_2)
    bboxes_sim = bboxes_similarity(labels_1, bboxes_1, labels_2, bboxes_2)
    return labels_weight * labels_sim + bboxes_weight * bboxes_sim

def compute_maximum_iou(
    labels_1: torch.Tensor,
    bboxes_1: torch.Tensor,
    labels_2: list[torch.Tensor],
    bboxes_2: list[torch.Tensor],
    labels_weight: float = 0.5,
    bboxes_weight: float = 0.5,
):
    scores = []
    for i in range(len(labels_2)):
        score = labels_bboxes_similarity(
            labels_1, bboxes_1, labels_2[i], bboxes_2[i], labels_weight, bboxes_weight
        )
        scores.append(score)
    return scores

def eval_maximum_iou(layout_1: dict, reference_layouts: list[dict], labels_weight: float = 0.5, bboxes_weight: float = 0.5) -> tuple[float, list]:
    """
    Evaluate the maximum IoU between predicted and gold layout bboxes and labels.

    Args:
        layout_1 (dict): Predicted layout with 'category' and 'bbox' keys.
        reference_layouts (list[dict]): List of gold layouts with 'category' and 'bbox' keys.
        labels_weight (float): Weight for label similarity.
        bboxes_weight (float): Weight for bbox similarity.

    Returns:
        float: The maximum IoU score.
        list: The IoU scores for each reference layout.
    """
    labels_1 = torch.tensor(layout_1["category"], dtype=torch.int64)
    bboxes_1 = torch.tensor(layout_1["bbox"], dtype=torch.float32)
    reference_labels = [
        torch.tensor(layout["category"], dtype=torch.int64) for layout in reference_layouts
    ]
    reference_bboxes = [
        torch.tensor(layout["bbox"], dtype=torch.float32) for layout in reference_layouts
    ]
    try:
        max_iou_scores = compute_maximum_iou(
            labels_1=labels_1,
            bboxes_1=bboxes_1,
            labels_2=reference_labels,
            bboxes_2=reference_bboxes,
            labels_weight=labels_weight,
            bboxes_weight=bboxes_weight,
        )
        max_iou = torch.tensor(max_iou_scores).max().item()
        return max_iou, max_iou_scores
    except Exception as e:
        print(f"Warning: Exception {e} occurred during maximum IoU computation. Setting maximum IoU to 0.")
        return 0, []

def eval_maximum_iou_pair(pred_bboxes: list, pred_labels: list, gold_bboxes: list, gold_labels: list) -> float:
    """
    Evaluate the maximum IoU between predicted and gold layout bboxes and labels.

    Args:
        pred_bboxes (list): List of predicted layout bounding boxes.
        pred_labels (list): List of predicted layout labels.
        gold_bboxes (list): List of gold layout bounding boxes.
        gold_labels (list): List of gold layout labels.

    Returns:
        float: The average maximum IoU score.
    """
    max_ious = []
    for l1, b1, l2, b2 in zip(pred_labels, pred_bboxes, gold_labels, gold_bboxes):
        l1 = torch.tensor(l1, dtype=torch.int64)
        b1 = torch.tensor(b1, dtype=torch.float32)
        l2 = torch.tensor(l2, dtype=torch.int64)
        b2 = torch.tensor(b2, dtype=torch.float32)
        try:
            max_iou = compute_maximum_iou(
                labels_1=l1,
                bboxes_1=b1,
                labels_2=[l2],
                bboxes_2=[b2],
            )
        except Exception as e:
            print(f"Warning: Exception {e} occurred during maximum IoU computation. Setting maximum IoU to 0.")
            max_iou = 0.0
        max_ious.append(max_iou)
    return np.mean(max_ious)
