import multiprocessing
from typing import Optional

import numpy as np

"""Compute the mean Intersection over Union (IoU) for a pair of layouts.
cf.) https://github.com/mayu-ot/ltsim/blob/60f3eacf60cc01a02cf7e6f6bcba0e01d8465b8a/src/layout_eval/measures/mean_iou.py
"""
MIN_VALUE = 0.0         # minimum value for bbox coordinates, used for clipping
MAX_VALUE = 9999999.0   # maximum value for bbox coordinates, used for clipping

def compute_mean_iou_for_layout_pair(layout_1: dict, layout_2: dict) -> float:
    """Compute class-wise mean IoU"""
    # get unique labels
    labels = np.unique(layout_1["category"] + layout_2["category"])
    # compute IoU for each label
    ious = []
    mask_size = 255

    # create mask of bboxes
    mask_1 = np.zeros((mask_size, mask_size))
    mask_2 = np.zeros((mask_size, mask_size))

    for label in labels:
        # get bboxes for each label
        bboxes_1 = [
            layout_1["bbox"][i]
            for i in range(len(layout_1["bbox"]))
            if layout_1["category"][i] == label
        ]
        bboxes_2 = [
            layout_2["bbox"][i]
            for i in range(len(layout_2["bbox"]))
            if layout_2["category"][i] == label
        ]

        # when label is only appear in one layout
        if len(bboxes_1) == 0 or len(bboxes_2) == 0:
            ious.append(0)
            continue

        for bbox in bboxes_1:
            bbox = np.clip(bbox, MIN_VALUE, MAX_VALUE)   # clip to safe range
            _l, _t, _r, _b = np.asarray(bbox) * mask_size
            mask_1[int(_t) : int(_b), int(_l) : int(_r)] = 1
        for bbox in bboxes_2:
            bbox = np.clip(bbox, MIN_VALUE, MAX_VALUE)   # clip to safe range
            _l, _t, _r, _b = np.asarray(bbox) * mask_size
            mask_2[int(_t) : int(_b), int(_l) : int(_r)] = 1

        # compute IoU
        intersection = np.logical_and(mask_1, mask_2)
        union = np.logical_or(mask_1, mask_2)
        if np.sum(union) == 0:  # can happen when elements are too small
            iou = 0
        else:
            iou = np.sum(intersection) / np.sum(union)
        ious.append(iou)

        # clear mask
        mask_1[:] = 0
        mask_2[:] = 0

    return ious


def compute_mean_iou_for_layout_set(
    layouts_gt: list[dict],
    layouts_generated: list[dict],
    disable_parallel: bool = True,
    n_jobs: Optional[int] = None,
) -> float:
    """Compute layout-to-layout similarity and average over layout pairs. Note that this is different from layouts-to-layouts similarity."""
    assert len(layouts_gt) == len(layouts_generated)
    args = list(zip(layouts_gt, layouts_generated))
    if disable_parallel:
        scores = []
        for arg in args:
            scores.append(compute_mean_iou_for_layout_pair(*arg))
    else:
        with multiprocessing.Pool(n_jobs) as p:
            scores = p.starmap(compute_mean_iou_for_layout_pair, args)
    return np.array(scores).mean()


def eval_mean_iou(pred_bboxes: list, gold_bboxes: list, pred_labels: list, gold_labels: list) -> float:
    """
    Evaluate the mean IoU between predicted and gold layout bboxes and labels.

    Args:
        pred_bboxes (list[tuple[float, float, float, float]]): List of predicted bounding boxes.
        gold_bboxes (list[tuple[float, float, float, float]]): List of ground truth bounding boxes.
        pred_labels (list[int]): List of predicted labels.
        gold_labels (list[int]): List of ground truth labels.

    Returns:
        tuple: A tuple containing the average overlap and alignment scores.
    """
    mean_ious = []
    for pbs, gbs, pls, gls in zip(pred_bboxes, gold_bboxes, pred_labels, gold_labels):
        assert len(pbs) == len(pls), "Predicted bounding boxes and labels must have the same length."
        assert len(gbs) == len(gls), "Gold bounding boxes and labels must have the same length."
        pred_miou_format = {
            "category": pls,
            "bbox": pbs,
        }
        gold_miou_format = {
            "category": gls,
            "bbox": gbs,
        }
        try:
            ious = compute_mean_iou_for_layout_pair(gold_miou_format, pred_miou_format)
            mean_iou = np.mean(ious)
        except Exception as e:
            print(f"Warning: Exception {e} occurred during mean IoU computation. Setting mean IoU to 0.")
            mean_iou = 0.0
        mean_ious.append(mean_iou)
    return np.mean(mean_ious)
