import argparse
import random
from pathlib import Path

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.datasets.utils.path_registry import SciPostGenPath
from paper2layout.tasks import LayoutVisualizer

random.seed(42)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize layout generation results.")
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--scale-factor", type=float, default=0.2, help="Scale factor for the layout visualization.")
    return parser.parse_args()


def main():
    args = parse_args()
    visualizer = LayoutVisualizer(scale_factor=args.scale_factor)

    splits = ["train", "dev", "test"]

    for split in splits:
        dataset = SciPostGenMMDataset(
            dataset_root=args.dataset_root,
            split=split,
            pool_size=-1,
            metadata_only=True,
        )
        path_registry: SciPostGenPath = dataset.path_registry
        output_dir = path_registry.poster.poster_dir / "layout" / split
        output_dir.mkdir(parents=True, exist_ok=True)

        for example_id in dataset.example_ids:
            example = dataset[dataset.example_id2idx[example_id]]["metadata"]
            gold_layout = example.poster.layout
            canvas_width, canvas_height = int(gold_layout.canvasWidth), int(gold_layout.canvasHeight)
            gold_labels = [block.typeId for block in gold_layout.layoutBlocks]
            gold_bboxes = [block.layoutStyle.bbox_px for block in gold_layout.layoutBlocks]

            image = visualizer(labels=gold_labels, bboxes=gold_bboxes, canvas_width=canvas_width, canvas_height=canvas_height)
            image.save(output_dir / f"{example_id}.png")

if __name__ == "__main__":
    main()
