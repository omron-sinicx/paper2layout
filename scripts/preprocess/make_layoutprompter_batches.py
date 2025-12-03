import argparse
import json
from pathlib import Path

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.tasks.layoutprompter.prompt_build import PromptBuilder
from paper2layout.tasks.layoutprompter.serialization import LAYOUT_GENERATION_PREAMBLE
from paper2layout.utils.const import GPT5Params
from paper2layout.utils.schema import SciPostGen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict layouts for a given dataset.")
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--layout-root", type=Path, required=True, help="Path to the output directory for predicted layouts.")
    parser.add_argument("--testing-split", type=str, default="test", choices=["dev", "test"], help="Split of the dataset to evaluate on.")
    parser.add_argument("--model-card", type=str, default="gpt-5-mini") # or gpt-5
    parser.add_argument("--task", type=str, default="unconditional", help="Task type for the serializer.")
    parser.add_argument("--num-k", type=int, default=1, help="Number of few-shot examples to use for prompt.")
    parser.add_argument("--pool-size", type=int, default=-1, help="Pool size for the test split to create the batch.")
    return parser.parse_args()

def make_batch(
    args: argparse.Namespace,
) -> list:
    retrieved_layouts_dir = Path(args.layout_root) / f"retrieved_{args.testing_split}"

    train_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="train",
        pool_size=-1,
        metadata_only=True,
    )

    test_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split=args.testing_split,
        pool_size=args.pool_size,
        metadata_only=True,
    )

    mapper_path = retrieved_layouts_dir / "example_ids_lists.json"
    example_id_mapper = json.load(open(mapper_path, "r", encoding="utf-8"))
    prompt_builder = PromptBuilder(task=args.task)

    batch_input: list = []
    for test_data in test_dataset:
        test_example: SciPostGen = test_data["metadata"]

        # retrieved results
        test_eid = test_example.example_id
        train_example_topk: list[SciPostGen] = []
        if args.num_k > 0:
            for example_id in example_id_mapper[test_eid][:args.num_k]:
                train_example_topk.append(
                    train_dataset[
                        train_dataset.example_id2idx[example_id]
                    ]["metadata"]
                )

        user_prompt: str = prompt_builder.build_prompt(
            train_examples=train_example_topk,
            test_example=test_example,
        )

        entry: dict = {
            "custom_id": test_example.example_id,
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": args.model_card,
                "messages": [
                    {"role": "system", "content": LAYOUT_GENERATION_PREAMBLE},
                    {"role": "user", "content": user_prompt}
                ],
                "max_completion_tokens": GPT5Params.MAX_TOKENS.value,
                "frequency_penalty": GPT5Params.FREQUENCY_PENALTY.value,
                "presence_penalty": GPT5Params.PRESENCE_PENALTY.value,
                "n": GPT5Params.NUM_RETURNS.value,
                "seed": GPT5Params.SEED.value,
                "reasoning_effort": "low" if "mini" in args.model_card else "minimal", # minimal or low
            }
        }
        batch_input.append(entry)
    return batch_input


def main():
    args = parse_args()
    if args.pool_size == -1:
        batch_output_dir = Path(args.layout_root) / args.task / f"{args.model_card}_{args.num_k}-shot_all-examples" / "batches"
    else:
        batch_output_dir = Path(args.layout_root) / args.task / f"{args.model_card}_{args.num_k}-shot_{args.pool_size}-examples" / "batches"
    batch_output_dir.mkdir(parents=True, exist_ok=True)
    batch_input = make_batch(args)

    with open(batch_output_dir / "batch_input.jsonl", "w", encoding="utf-8") as f:
        for entry in batch_input:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
