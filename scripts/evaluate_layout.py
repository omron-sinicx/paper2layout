import argparse
import json
from pathlib import Path

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.metrics.layout import (
    eval_alignment,
    eval_count_stats,
    eval_ltsim,
    eval_maximum_iou_pair,
    eval_mean_iou,
    eval_overlap,
)
from paper2layout.utils.schema.layout import HTMLLayout
from paper2layout.utils.utils import convert_xywh_to_ltrb


def evaluate_layouts(dataset: SciPostGenMMDataset, predicted_layouts: dict[str, HTMLLayout]) -> tuple[dict, dict]:
    """Evaluate the predicted layouts against the dataset."""
    # assert len(dataset) == len(predicted_layouts), "Mismatch between dataset size and predicted layouts size."

    pred_ltrb_bboxes, gold_ltrb_bboxes = [], []
    pred_labels, gold_labels = [], []

    for data in dataset:
        if data["example_id"] not in predicted_layouts.keys():
            continue
        example = data["metadata"]
        gold_layout: HTMLLayout = example.poster.layout
        pred_layout: HTMLLayout = predicted_layouts[example.example_id]

        canvas_width_gold = int(gold_layout.canvasWidth)
        canvas_height_gold = int(gold_layout.canvasHeight)

        canvas_width_pred = int(pred_layout.canvasWidth)
        canvas_height_pred = int(pred_layout.canvasHeight)

        # compute to predicted layout
        pred_normed_bbox_xywh = [block.layoutStyle.bbox.normalized_bbox(width=canvas_width_pred, height=canvas_height_pred) for block in pred_layout.layoutBlocks]
        pred_ltrb_bboxes.append([convert_xywh_to_ltrb(bbox) for bbox in pred_normed_bbox_xywh])
        pred_labels.append([block.typeId for block in pred_layout.layoutBlocks])

        gold_normed_bbox_xywh = [block.layoutStyle.bbox.normalized_bbox(width=canvas_width_gold, height=canvas_height_gold) for block in gold_layout.layoutBlocks]
        gold_ltrb_bboxes.append([convert_xywh_to_ltrb(bbox) for bbox in gold_normed_bbox_xywh])
        gold_labels.append([block.typeId for block in gold_layout.layoutBlocks])

    ltsim = eval_ltsim(pred_bboxes=pred_ltrb_bboxes, gold_bboxes=gold_ltrb_bboxes, pred_labels=pred_labels, gold_labels=gold_labels)
    mean_iou = eval_mean_iou(pred_bboxes=pred_ltrb_bboxes, gold_bboxes=gold_ltrb_bboxes, pred_labels=pred_labels, gold_labels=gold_labels)
    max_iou = eval_maximum_iou_pair(pred_bboxes=pred_ltrb_bboxes, pred_labels=pred_labels, gold_bboxes=gold_ltrb_bboxes, gold_labels=gold_labels)
    count_mean, count_std = eval_count_stats(gold_labels=gold_labels, pred_labels=pred_labels)
    pred_overlap = eval_overlap(bboxes=pred_ltrb_bboxes)
    pred_alignment = eval_alignment(bboxes=pred_ltrb_bboxes)
    gold_overlap = eval_overlap(bboxes=gold_ltrb_bboxes)
    gold_alignment = eval_alignment(bboxes=gold_ltrb_bboxes)

    pred_results = {
        "overlap": pred_overlap,
        "alignment": pred_alignment,
        "mean_iou": mean_iou,
        "maximum_iou": max_iou,
        "ltsim": ltsim,
        "count_mean": count_mean,
        "count_std": count_std,
    }
    gold_results = {
        "overlap": gold_overlap,
        "alignment": gold_alignment
    }
    return pred_results, gold_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the model on the dataset.")
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--exp-dir", type=Path, default="path/to/outputs/layout/task", help="Path to output directory. e.g.) ./outputs/layout/model_card/{dev,test}/yyyy-mm-dd-hh-mm-ss/layout")
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test"], help="Split of the SciPostGen dataset to evaluate")
    return parser.parse_args()

def process(args: argparse.Namespace, dataset: SciPostGenMMDataset, topk: int = 1):
    # input/output dirs
    layout_dir = args.exp_dir / f"top-{topk}"
    output_dir = layout_dir / "evaluation_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    # load predicted layouts
    layout_paths = list(layout_dir.glob("*.json"))
    assert layout_paths, "No layout files found in the specified directory."
    predicted_layouts: dict[str, HTMLLayout] = {}
    for layout_path in layout_paths:
        predicted_layouts[layout_path.stem] = HTMLLayout.from_json(
            layout_path.read_text(encoding="utf-8")
        )

    # evaluate the layouts
    pred_res, gold_res = evaluate_layouts(dataset, predicted_layouts)
    results = {
        "split": args.split,
        "total_examples": len(dataset),
        "gold_results": gold_res,
        "pred_results": pred_res,
    }

    with open(output_dir / f"evaluation_{args.split}.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

def main():
    args = parse_args()
    dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split=args.split,
        metadata_only=True,
        pool_size=-1,
    )

    for topk in [1, 2, 3]:
        process(args, dataset, topk=topk)

if __name__ == "__main__":
    main()
