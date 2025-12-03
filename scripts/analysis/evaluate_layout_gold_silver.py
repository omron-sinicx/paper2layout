# https://github.com/creative-graphic-design/huggingface-evaluate_layout-metrics
import argparse
from pathlib import Path

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.metrics.layout import (
    eval_alignment,
    eval_count_stats,
    eval_ltsim,
    eval_mean_iou,
    eval_overlap,
)
from paper2layout.utils.schema.layout import HTMLLayout
from paper2layout.utils.utils import convert_xywh_to_ltrb


def evaluate_layouts(dataset: SciPostGenMMDataset) -> tuple[dict, dict]:
    """Evaluate the predicted layouts against the dataset."""
    # assert len(dataset) == len(predicted_layouts), "Mismatch between dataset size and predicted layouts size."

    silver_ltrb_bboxes, gold_ltrb_bboxes = [], []
    silver_labels, gold_labels = [], []

    for data in dataset:
        example = data["metadata"]
        layout = example.poster.layout

        # NOTE: gold canvas size == silver canvas size
        canvas_width = int(layout.canvasWidth)
        canvas_height = int(layout.canvasHeight)

        gold_layout: HTMLLayout = example.poster.layout
        silver_layout: HTMLLayout = example.poster.layout_silver

        # compute to predicted layout
        silver_normed_bbox_xywh = [block.layoutStyle.bbox.normalized_bbox(width=canvas_width, height=canvas_height) for block in silver_layout.layoutBlocks]
        silver_ltrb_bboxes.append([convert_xywh_to_ltrb(bbox) for bbox in silver_normed_bbox_xywh])
        silver_labels.append([block.typeId for block in silver_layout.layoutBlocks])

        gold_normed_bbox_xywh = [block.layoutStyle.bbox.normalized_bbox(width=canvas_width, height=canvas_height) for block in gold_layout.layoutBlocks]
        gold_ltrb_bboxes.append([convert_xywh_to_ltrb(bbox) for bbox in gold_normed_bbox_xywh])
        gold_labels.append([block.typeId for block in gold_layout.layoutBlocks])

    ltsim = eval_ltsim(pred_bboxes=silver_ltrb_bboxes, gold_bboxes=gold_ltrb_bboxes, pred_labels=silver_labels, gold_labels=gold_labels)
    mean_iou = eval_mean_iou(pred_bboxes=silver_ltrb_bboxes, gold_bboxes=gold_ltrb_bboxes, pred_labels=silver_labels, gold_labels=gold_labels)
    count_mean, count_std = eval_count_stats(gold_labels=gold_labels, pred_labels=silver_labels)
    pred_overlap = eval_overlap(bboxes=silver_ltrb_bboxes)
    pred_alignment = eval_alignment(bboxes=silver_ltrb_bboxes)
    gold_overlap = eval_overlap(bboxes=gold_ltrb_bboxes)
    gold_alignment = eval_alignment(bboxes=gold_ltrb_bboxes)

    pred_results = {
        "overlap": pred_overlap,
        "alignment": pred_alignment,
        "mean_iou": mean_iou,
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
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test"], help="Split of the SciPostGen dataset to evaluate")
    return parser.parse_args()

def main():
    args = parse_args()

    # Ensure output directory exists
    output_dir = Path(f"./outputs/layout_eval_gold_silver/{args.split}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset (dev or test split)
    dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split=args.split,
        metadata_only=True
    )

    # Evaluate the layouts
    with open(output_dir / f"evaluation_{args.split}.txt", "w") as f:
        f.write(f"Evaluating layouts for split: {args.split}\n")
        f.write(f"Total examples: {len(dataset)}\n")
        pred1, gold1 = evaluate_layouts(dataset)
        f.write(f"Gold Layouts - Overlap: {gold1['overlap']:.4f}, Alignment: {gold1['alignment']:.4f}\n")
        f.write(f"Pred Layouts - Overlap: {pred1['overlap']:.4f}, Alignment: {pred1['alignment']:.4f}, MeanIoU(b/w gold-pred): {pred1['mean_iou']}, LTSim: {pred1['ltsim']:.4f}, Count Mean: {pred1['count_mean']}, Count Std: {pred1['count_std']}\n")

if __name__ == "__main__":
    main()
