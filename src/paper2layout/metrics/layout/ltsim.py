import multiprocessing
from typing import Optional

import numpy as np
import ot

from ..utils import compute_iou_from_ltrb

MIN_VALUE = 0.0         # minimum value for bbox coordinates, used for clipping
MAX_VALUE = 9999999.0   # maximum value for bbox coordinates, used for clipping

def provide_cost_mat_and_dual_var(layout_1: dict, layout_2: dict, g_iou=True):
    N = len(layout_1["category"])
    M = len(layout_2["category"])

    # compute IoU matrix
    bbox_1 = np.array(layout_1["bbox"])
    bbox_1 = np.clip(bbox_1, MIN_VALUE, MAX_VALUE)  # clip to safe range
    bbox_2 = np.array(layout_2["bbox"])
    bbox_2 = np.clip(bbox_2, MIN_VALUE, MAX_VALUE)  # clip to safe range

    iou_mat = compute_iou_from_ltrb(
        bbox_1,
        bbox_2,
        generalized=g_iou,
    )
    if g_iou:
        iou_cost_mat = 1 - (iou_mat + 1) * 0.5
    else:
        iou_cost_mat = 1 - iou_mat

    # compute label difference matrix
    # 0 for same label, 1 for different label
    label_diff_mat = np.zeros((N, M))
    for i, c1 in enumerate(layout_1["category"]):
        for j, c2 in enumerate(layout_2["category"]):
            label_diff_mat[i, j] = 0 if c1 == c2 else 1

    cost_mat = iou_cost_mat * 0.5 + label_diff_mat * 0.5

    # define source and target distributions
    a = np.ones(N) / N
    b = np.ones(M) / M

    return a, b, cost_mat


def compute_emd_between_layout(
    layout_1: dict,
    layout_2: dict,
    mat_provider: callable,
    post_process: callable = None,
    return_log: bool = False,
) -> float:
    """Compute OT cost between two layouts"""
    n_elem = len(layout_1["category"])
    m_elem = len(layout_2["category"])

    # if layout dict is identical
    if layout_1 == layout_2:
        return 0.0

    # if one of the layout is empty
    if n_elem == 0 or m_elem == 0:
        return 1.0

    a, b, cost_mat = mat_provider(layout_1, layout_2)
    ot_mat = ot.emd(a, b, cost_mat)  # return the OT matrix
    if post_process is not None:
        ot_mat = post_process(ot_mat)

    if return_log:
        return np.sum(ot_mat * cost_mat), {
            "ot_mat": ot_mat,
            "cost_mat": cost_mat,
        }

    return np.sum(ot_mat * cost_mat)


def compute_ltsim_between_layout(layout_1: dict, layout_2: dict) -> float:
    cost = compute_emd_between_layout(layout_1, layout_2, provide_cost_mat_and_dual_var)
    return np.exp(-cost)


def compute_ltsim_for_layout_set(
    layouts_gt: list[dict],
    layouts_generated: list[dict],
    disable_parallel: bool = True,
    n_jobs: Optional[int] = None,
) -> float:
    """Compute ltsim for a list of paired layouts

    Args:
        layouts_gt (list[dict]): list of reference layouts. i-th layout is paired with i-th layout in layouts_generated.
        layouts_generated (list[dict]): list of generated layouts to be compared with layouts_gt
        disable_parallel (bool, optional): Defaults to True.
        n_jobs (Optional[int], optional): Defaults to None.

    Returns:
        float: average of ltsim scores for all pairs
    """
    assert len(layouts_gt) == len(layouts_generated)
    args = list(zip(layouts_gt, layouts_generated))
    if disable_parallel:
        scores = []
        for arg in args:
            scores.append(compute_ltsim_between_layout(*arg))
    else:
        with multiprocessing.Pool(n_jobs) as p:
            scores = p.starmap(compute_ltsim_between_layout, args)
    return np.array(scores)


# convert cost func into kernel function
def convert_costfnc_to_kernel(cost_fnc: callable):
    def kernel(x, y):
        return np.exp(-cost_fnc(x, y))
    return kernel

def eval_ltsim(pred_bboxes: list, gold_bboxes: list, pred_labels: list, gold_labels: list) -> float:
    """
    Evaluate the LTSim score between predicted and gold layout bboxes and labels.

    Args:
        pred_bboxes (list[tuple[float, float, float, float]]): List of predicted bounding boxes.
        gold_bboxes (list[tuple[float, float, float, float]]): List of ground truth bounding boxes.
        pred_labels (list[int]): List of predicted labels.
        gold_labels (list[int]): List of ground truth labels.

    Returns:
        float: The LTSim score.
    """
    ltsims = []
    for pbs, gbs, pls, gls in zip(pred_bboxes, gold_bboxes, pred_labels, gold_labels):
        assert len(pbs) == len(pls), "Predicted bounding boxes and labels must have the same length."
        assert len(gbs) == len(gls), "Gold bounding boxes and labels must have the same length."
        pred_ltsim_format = {
            "category": pls,
            "bbox": pbs,
        }
        gold_ltsim_format = {
            "category": gls,
            "bbox": gbs,
        }
        try:
            ltsim = compute_ltsim_between_layout(gold_ltsim_format, pred_ltsim_format)
        except Exception as e:
            print(f"Warning: Exception {e} occurred during LTSim computation. Setting LTSim to 0.")
            ltsim = 0.0
        ltsims.append(ltsim)
    return np.mean(ltsims)
