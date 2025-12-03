import argparse
import json
from pathlib import Path

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.tasks.layoutprompter.parsing import string_to_html_layout
from paper2layout.tasks.layoutprompter.ranker import LayoutRanker
from paper2layout.utils.const import DUMMY_LAYOUT
from paper2layout.utils.schema import HTMLLayout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict layouts for a given dataset.")
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--layout-root", type=Path, help="Path to the output directory for predicted layouts.")
    parser.add_argument("--task", type=str, default="unconditional", help="Task type for the serializer.")
    parser.add_argument("--exp-name", type=str, help="Experiment name. e.g.,) gpt-5-mini_x-shot_y-examples")
    return parser.parse_args()

def main():
    args = parse_args()
    io_root = Path(args.layout_root) / args.task / args.exp_name
    predicted_batch_path = io_root / "batches" / "batch_output.jsonl"

    example_id2responses: dict[str, list[str]] = {}
    with open(predicted_batch_path, "r", encoding="utf-8") as f:
        for line in f:
            records = json.loads(line)
            example_id = records["custom_id"]
            example_id2responses[example_id] = [r["message"]["content"] for r in records["response"]["body"]["choices"]]

    dev_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="dev",
        pool_size=-1,
        metadata_only=True,
    )
    layout_ranker = LayoutRanker(val_dataset=dev_dataset)

    for example_id, responses in example_id2responses.items():
        html_layouts: list[HTMLLayout] = []
        for response in responses:
            try:
                html_layouts.append(string_to_html_layout(response))
            except Exception as e:
                print(f"Error processing response for example {example_id}: {e}")
                html_layouts.append(HTMLLayout.from_dict(DUMMY_LAYOUT))

        # ranking layouts by overlap, alignment, and max. IoU b/w dev split
        predicted_layouts = layout_ranker(
            predicted_layouts=html_layouts,
        )
        # save predicted layouts
        for top_k_idx, predicted_layout in enumerate(predicted_layouts):
            save_dir = io_root / f"top-{top_k_idx+1}"
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{example_id}.json"
            save_path.write_text(
                predicted_layout.to_json(indent=2, ensure_ascii=False),
            )

if __name__ == "__main__":
    main()
