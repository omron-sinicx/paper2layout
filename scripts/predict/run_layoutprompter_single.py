import argparse
import json
from pathlib import Path

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.tasks.layoutprompter.layout import generate_layout
from paper2layout.tasks.layoutprompter.prompt_build import PromptBuilder
from paper2layout.tasks.layoutprompter.ranker import LayoutRanker
from paper2layout.utils.schema import HTMLLayout, SciPostGen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict layouts for a given dataset.")
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--layout-root", type=Path, required=True, help="Path to the output directory for predicted layouts.")
    parser.add_argument("--testing-split", type=str, default="test", choices=["dev", "test"], help="Split of the dataset to evaluate on.")
    parser.add_argument("--model-card", type=str, default="gpt-5-mini") # gpt-5, gpt-5-mini, gpt-oss-120b
    parser.add_argument("--task", type=str, default="unconditional", help="Task type for the serializer.")
    parser.add_argument("--num-k", type=int, default=1, help="Number of few-shot examples to use for prompt.")
    return parser.parse_args()

def predict_one_example(train_examples: list[SciPostGen], test_example: SciPostGen, model_card: str, prompt_builder: PromptBuilder, ranker: LayoutRanker) -> list[HTMLLayout]:
    # building prompt for layout generation
    user_prompt: str = prompt_builder.build_prompt(
        train_examples=train_examples,
        test_example=test_example,
    )
    predicted_layouts: list[HTMLLayout] = generate_layout(user_prompt=user_prompt, model=model_card)
    # ranking layouts by overlap, alignment, and max. IoU b/w dev split
    try:
        ranked_layouts = ranker(
            predicted_layouts=predicted_layouts,
        )
        return ranked_layouts
    except Exception as e:
        print(f"Error occurred while ranking layouts: {e}")
        return predicted_layouts

def main():
    args = parse_args()
    retrieved_layouts_dir = Path(args.layout_root) / f"retrieved_{args.testing_split}"
    output_dir = Path(args.layout_root) / args.task / f"{args.model_card}_{args.num_k}-shot_all-examples"

    train_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="train",
        pool_size=-1,
        metadata_only=True,
    )

    dev_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="dev",
        pool_size=-1,
        metadata_only=True,
    )

    test_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="test",
        pool_size=-1,
        metadata_only=True,
    )

    mapper_path = retrieved_layouts_dir / "example_ids_lists.json"
    example_id_mapper = json.load(open(mapper_path, "r", encoding="utf-8"))
    prompt_builder = PromptBuilder(task=args.task)
    layout_ranker = LayoutRanker(val_dataset=dev_dataset)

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

        predicted_layouts = predict_one_example(
            train_examples=train_example_topk,
            test_example=test_example,
            model_card=args.model_card,
            prompt_builder=prompt_builder,
            ranker=layout_ranker,
        )
        # save predicted layouts
        for top_k_idx, predicted_layout in enumerate(predicted_layouts):
            save_dir = output_dir / f"top-{top_k_idx+1}"
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{test_example.example_id}.json"
            save_path.write_text(
                predicted_layout.to_json(indent=2, ensure_ascii=False),
            )

if __name__ == "__main__":
    main()
