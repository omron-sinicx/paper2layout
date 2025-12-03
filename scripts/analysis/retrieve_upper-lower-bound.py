import argparse
import json
from pathlib import Path

from paper2layout.datasets import SciPostGenMMDataset


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--result-file", type=Path, default="path/to/json", help="Path to json file of calclated upper-lower bound")
    parser.add_argument("--output-root", type=Path, default="./outputs/paper2layout_upper-bound", help="Path to output directory")
    parser.add_argument("--testing-split", type=str, default="test", choices=["dev", "test"], help="split of the SciPostGen")
    parser.add_argument("--top-k", type=int, default=10, help="Number of top-k examples to retrieve")
    return parser.parse_args()


def retrieve_upper_lower(args: argparse.Namespace, output_dir: Path) -> None:
    """Retrieve the layout for a given datastore"""
    example_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="train",
        pool_size=-1,
        metadata_only=True
    )

    upper_lower_bound_results: list[dict]
    with open(args.result_file, "r", encoding="utf-8") as f:
        upper_lower_bound_results = [json.loads(line) for line in f.readlines()]

    example_ids_mapper = {}
    for result in upper_lower_bound_results:
        testing_example_id = result["gold_id"]
        top_k_examples = result["top_k"][:args.top_k] # max_k = 10

        for idx, top_k_example in enumerate(top_k_examples):
            train_example_id = top_k_example["example_id"]
            train_idx = example_dataset.example_id2idx[train_example_id]
            train_example = example_dataset[train_idx]["metadata"]

            save_dir = output_dir / f"top-{idx+1}"
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{testing_example_id}.json"
            save_path.write_text(
                train_example.poster.layout.to_json(indent=2, ensure_ascii=False),
            )
            example_ids_mapper[testing_example_id] = [top["example_id"] for top in top_k_examples]

    output_path = output_dir / "example_ids_lists.json"
    json.dump(
        example_ids_mapper,
        open(output_path, "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2
    )

def main():
    args = _parse_args()
    output_dir = args.output_root / f"retrieved_{args.testing_split}"
    retrieve_upper_lower(args, output_dir)

if __name__ == "__main__":
    main()
