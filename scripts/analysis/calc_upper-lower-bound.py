import argparse
import json
from multiprocessing import Pool
from pathlib import Path
from typing import Callable

import numpy as np

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.metrics.layout.count_stats import (
    compute_count_stats_between_layout_pair,
)
from paper2layout.metrics.layout.ltsim import compute_ltsim_between_layout
from paper2layout.metrics.layout.mean_iou import compute_mean_iou_for_layout_pair
from paper2layout.utils.utils import convert_xywh_to_ltrb

TOP_BOTTOM_MAX_K = 10

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--split", type=str, default="train", choices=["train", "dev"], help="split of the SciPostGen")
    parser.add_argument("--output-dir", type=Path, default="./outputs/analysis/retrieval_upper-lower", help="Directory to save the output files")
    parser.add_argument("--result-file", type=Path, default=None, help="File to save the results")
    parser.add_argument("--pool-size", type=int, default=-1, help="Number of samples to load from the dataset. -1 means all samples.")
    return parser.parse_args()

def compute_top_bottom_scores(gold_layout: dict, pred_layouts: list[dict], metric_fn: Callable) -> dict:
    raw_scores = [metric_fn(pred, gold_layout) for pred in pred_layouts]
    scores = np.array(raw_scores)
    sorted_indices = np.argsort(-scores)    # sort by score descending
    top_k_idx = sorted_indices[:TOP_BOTTOM_MAX_K]
    bottom_k_idx = sorted_indices[-TOP_BOTTOM_MAX_K:][::-1]

    return {
        "gold_id": gold_layout["example_id"],
        "top_1_score": float(np.mean(scores[sorted_indices[0]])),
        "bottom_1_score": float(np.mean(scores[sorted_indices[-1]])),
        "top_k": [
            {
                "example_id": pred_layouts[idx]["example_id"],
                "score": float(scores[idx]),
            }
            for idx in top_k_idx
        ],
        "bottom_k": [
            {
                "example_id": pred_layouts[idx]["example_id"],
                "score": float(scores[idx]),
            }
            for idx in bottom_k_idx
        ],
    }

def compute_top_bottom_scores_with_stats(
    gold_layout: dict,
    pred_layouts: list[dict],
    metric_fn: Callable
) -> dict:
    stats = [metric_fn(pred, gold_layout) for pred in pred_layouts]  # [(mean, std), ...]
    means = np.array([s[0] for s in stats])
    stds = np.array([s[1] for s in stats])
    sorted_indices_means = np.argsort(np.abs(means))  # sort by mean ascending
    sorted_indices_std = np.argsort(stds)  # sort by std ascending

    mean_top_k_idx = sorted_indices_means[:TOP_BOTTOM_MAX_K]
    mean_bottom_k_idx = sorted_indices_means[-TOP_BOTTOM_MAX_K:][::-1]
    std_top_k_idx = sorted_indices_std[:TOP_BOTTOM_MAX_K]
    std_bottom_k_idx = sorted_indices_std[-TOP_BOTTOM_MAX_K:][::-1]

    return {
        "gold_id": gold_layout["example_id"],
        "top_1_mean": float(means[sorted_indices_means[0]]),
        "top_1_std": float(stds[sorted_indices_std[0]]),
        "bottom_1_mean": float(means[sorted_indices_means[-1]]),
        "bottom_1_std": float(stds[sorted_indices_std[-1]]),
        "top_k": [
            {
                "example_id_mean": pred_layouts[mean_idx]["example_id"],
                "example_id_std": pred_layouts[std_idx]["example_id"],
                "mean": float(means[mean_idx]),
                "std": float(stds[std_idx]),
            }
            for (mean_idx, std_idx) in zip(mean_top_k_idx, std_top_k_idx)
        ],
        "bottom_k": [
            {
                "example_id_mean": pred_layouts[mean_idx]["example_id"],
                "example_id_std": pred_layouts[std_idx]["example_id"],
                "mean": float(means[mean_idx]),
                "std": float(stds[std_idx]),
            }
            for (mean_idx, std_idx) in zip(mean_bottom_k_idx, std_bottom_k_idx)
        ],
    }

def export_top_bottom_parallel(
    gold_layouts: list[dict],
    pred_layouts: list[dict],
    metric_fn,
    do_calc_stats: bool = False,
    n_jobs: int = None,
) -> list[list[str]]:
    args = [(gold, pred_layouts, metric_fn) for gold in gold_layouts]
    if do_calc_stats:
        compute_func = compute_top_bottom_scores_with_stats
    else:
        compute_func = compute_top_bottom_scores
    with Pool(n_jobs) as pool:
        results = pool.starmap(compute_func, args)
    return results

def print_results(result_file: Path, metrics_name: str) -> None:
    """Print the top and bottom scores from the result file"""
    with open(result_file, "r") as f:
        results = [json.loads(line) for line in f]

    if "Count" in metrics_name:
        top_1_means = [result["top_1_mean"] for result in results]
        bottom_1_means = [result["bottom_1_mean"] for result in results]
        print(f"{metrics_name} Upper-bound in retrieval (top-k, mean): mean {np.mean(top_1_means)}, std {np.std(top_1_means)}")
        print(f"{metrics_name} Lower-bound in retrieval (bottom-k, mean): mean {np.mean(bottom_1_means)}, std {np.std(bottom_1_means)}")

        top_1_scores = [result["top_1_std"] for result in results]
        bottom_1_scores = [result["bottom_1_std"] for result in results]

    else:
        top_1_scores = [result["top_1_score"] for result in results]
        bottom_1_scores = [result["bottom_1_score"] for result in results]
    assert len(top_1_scores) == len(bottom_1_scores), "Top and bottom scores must have the same length."

    print(f"{metrics_name} Upper-bound in retrieval: mean {np.mean(top_1_scores)}, std {np.std(top_1_scores)}")
    print(f"{metrics_name} Lower-bound in retrieval: mean {np.mean(bottom_1_scores)}, std {np.std(bottom_1_scores)}")


def save_results(results: list[dict], output_path: Path) -> None:
    """Save the results to a JSON file and print the top and bottom scores"""
    with open(output_path, "w") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")


def predict_layout(args: argparse.Namespace) -> None:
    """Predict the layout for a given dataset using a specified GPT model"""
    example_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split=args.split,
        pool_size=args.pool_size,
        metadata_only=True,
    )
    testing_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="test",
        pool_size=-1,
        metadata_only=True,
    )

    gold_ltrb_bboxes = []
    gold_labels = []
    for gold_data in testing_dataset:
        metadata = gold_data["metadata"]
        gold_layout = metadata.poster.layout
        canvas_width = int(gold_layout.canvasWidth)
        canvas_height = int(gold_layout.canvasHeight)

        gold_normed_bboxes_xywh = [block.layoutStyle.bbox.normalized_bbox(width=canvas_width, height=canvas_height) for block in gold_layout.layoutBlocks]
        gold_ltrb_bboxes.append([convert_xywh_to_ltrb(bbox) for bbox in gold_normed_bboxes_xywh])
        gold_labels.append([block.typeId for block in gold_layout.layoutBlocks])

    pred_ltrb_bboxes = []
    pred_labels = []
    for pred_data in example_dataset:
        metadata = pred_data["metadata"]
        pred_layout = metadata.poster.layout
        canvas_width = int(pred_layout.canvasWidth)
        canvas_height = int(pred_layout.canvasHeight)

        pred_normed_bboxes_xywh = [block.layoutStyle.bbox.normalized_bbox(width=canvas_width, height=canvas_height) for block in pred_layout.layoutBlocks]
        pred_ltrb_bboxes.append([convert_xywh_to_ltrb(bbox) for bbox in pred_normed_bboxes_xywh])
        pred_labels.append([block.typeId for block in pred_layout.layoutBlocks])

    gold_layouts = [{"example_id": gold_data["metadata"].example_id, "bbox": bboxes, "category": labels} for gold_data, bboxes, labels in zip(testing_dataset, gold_ltrb_bboxes, gold_labels)]
    pred_layouts = [{"example_id": pred_data["metadata"].example_id, "bbox": bboxes, "category": labels} for pred_data, bboxes, labels in zip(example_dataset, pred_ltrb_bboxes, pred_labels)]

    count_stats_upper_lower_results = export_top_bottom_parallel(
        gold_layouts=gold_layouts,
        pred_layouts=pred_layouts,
        metric_fn=compute_count_stats_between_layout_pair,
        do_calc_stats=True,
    )
    miou_upper_lower_results = export_top_bottom_parallel(
        gold_layouts=gold_layouts,
        pred_layouts=pred_layouts,
        metric_fn=compute_mean_iou_for_layout_pair,
    )
    ltsim_upper_lower_results = export_top_bottom_parallel(
        gold_layouts=gold_layouts,
        pred_layouts=pred_layouts,
        metric_fn=compute_ltsim_between_layout,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_cerror_path = args.output_dir / "type_count_upper_lower.jsonl"
    save_results(
        results=count_stats_upper_lower_results,
        output_path=output_cerror_path,
    )
    print_results(output_cerror_path, "Type Count")

    output_miou_path = args.output_dir / "miou_upper_lower.jsonl"
    save_results(
        results=miou_upper_lower_results,
        output_path=output_miou_path,
    )
    print_results(output_miou_path, "Mean IoU")

    output_ltsim_path = args.output_dir / "ltsim_upper_lower.jsonl"
    save_results(
        results=ltsim_upper_lower_results,
        output_path=output_ltsim_path,
    )
    print_results(output_ltsim_path, "LTSim")


def main():
    args = _parse_args()
    if args.result_file:
        metric_name: str = args.result_file.stem
        print_results(args.result_file, metric_name)
        return
    predict_layout(args)


if __name__ == "__main__":
    main()
