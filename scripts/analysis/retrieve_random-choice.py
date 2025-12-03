import argparse
import json
import random
from pathlib import Path

from paper2layout.datasets import SciPostGenMMDataset

random.seed(42)
TOP_BOTTOM_MAX_K = 10

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--output-root", type=Path, default="./outputs/paper2layout_random_choice", help="Path to output directory")
    parser.add_argument("--testing-split", type=str, default="test", choices=["dev", "test"], help="split of the SciPostGen")
    return parser.parse_args()


def retrieve_random_choice(args: argparse.Namespace, output_dir: Path) -> None:
    """Retrieve the layout for a given datastore"""
    example_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="train",
        pool_size=-1,
        metadata_only=True
    )
    testing_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split=args.testing_split,
        pool_size=-1,
        metadata_only=True
    )

    example_ids_mapper = {}
    for scipostgen_data in testing_dataset:
        testing_example_id = scipostgen_data["example_id"]

        # Randomly select three examples from the training dataset
        train_example_ids = []
        for idx in range(TOP_BOTTOM_MAX_K):
            train_example_id = random.choice(
                example_dataset.example_ids
            )
            train_idx = example_dataset.example_id2idx[train_example_id]
            train_example = example_dataset[train_idx]["metadata"]

            save_dir = output_dir / f"top-{idx+1}"
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{testing_example_id}.json"
            save_path.write_text(
                train_example.poster.layout.to_json(indent=2, ensure_ascii=False),
            )
            train_example_ids.append(train_example_id)
        example_ids_mapper[testing_example_id] = train_example_ids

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
    retrieve_random_choice(args, output_dir)

if __name__ == "__main__":
    main()
