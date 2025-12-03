from collections import Counter

import numpy as np


# NOTE: 1-to-1
def compute_count_stats_between_layout_pair(layout_1: dict, layout_2: dict) -> tuple[float, float]:
    layout1_labels = layout_1["category"]
    layout2_labels = layout_2["category"]

    l1_count = Counter(layout1_labels)
    l2_count = Counter(layout2_labels)
    all_labels = sorted(set(l1_count.keys()).union(set(l2_count.keys())))
    gold_vec = np.array([l1_count.get(label, 0) for label in all_labels])
    pred_vec = np.array([l2_count.get(label, 0) for label in all_labels])
    diff = gold_vec - pred_vec

    return np.mean(diff), np.std(diff)

# NOTE: many-to-many
def eval_count_stats(gold_labels: list, pred_labels: list) -> tuple[float, float]:
    """
    Evaluate the category count metrics between predicted and gold layout labels.

    Args:
        gold_labels (list): List of gold labels.
        pred_labels (list): List of predicted labels.

    Returns:
        float: mean of the differences between gold and predicted counts.
        float: standard deviation of the differences between gold and predicted counts.
    """
    count_mean = []
    count_std = []
    assert len(gold_labels) == len(pred_labels), "Gold labels and predicted labels must have the same length."

    # count frequencies for each label
    for gls, pls in zip(gold_labels, pred_labels):
        gold_counts = Counter(gls)
        pred_counts = Counter(pls)

        # union of all unique labels
        all_labels = sorted(set(gold_counts.keys()).union(set(pred_counts.keys())))

        # construct aligned count vectors
        gold_vec = np.array([gold_counts.get(label, 0) for label in all_labels])
        pred_vec = np.array([pred_counts.get(label, 0) for label in all_labels])
        diff = gold_vec - pred_vec

        count_mean.append(np.mean(diff))
        count_std.append(np.std(diff))

    return np.mean(count_mean), np.mean(count_std)
