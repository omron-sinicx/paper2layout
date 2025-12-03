import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from paper2layout.dataloader import SciPostGenMMDataLoader
from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.tasks import LayoutRetrieverEmbedding

MAX_K = 10

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--output-root", type=Path, default="./outputs/layout", help="Path to output directory")
    parser.add_argument("--testing-split", type=str, default="test", choices=["dev", "test"], help="split of the SciPostGen")
    parser.add_argument("--vector-store-dir", type=Path, default="path/to/embeddings", help="Path to embeddings directory")
    parser.add_argument("--encoder-path", type=Path, default="path/to/model.pt", help="Path to the pre-trained paper encoder model")
    parser.add_argument(
        "--task", type=str, default="paper2layout", choices=["paper2layout", "layout2layout", "paper2layout", "poster2poster",  "figure2layout", "table2layout", "figure2poster", "table2poster", "table2poster"],
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for the dataloader")
    parser.add_argument(
        "--num-chunks", type=int, default=8, help="Number of chunks for paper pages, figures, or tabs (e.g., 8 for multi-page papers)"
    )
    parser.add_argument("--train-pool-size", type=int, default=-1, help="Pool size for the dataset. -1 means no limit.")
    return parser.parse_args()

def retrieve_layouts(args: argparse.Namespace, output_dir: Path) -> None:
    tokenizer = "microsoft/deberta-v3-base"
    image_processor = "microsoft/dit-base"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    example_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="train",
        tokenizer=tokenizer,
        image_processor=image_processor,
        num_chunks=args.num_chunks,
        pool_size=args.train_pool_size,
        metadata_only=True,
    )
    testing_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split=args.testing_split,
        tokenizer=tokenizer,
        image_processor=image_processor,
        num_chunks=args.num_chunks,
        metadata_only=False,
    )
    testing_dataloader = SciPostGenMMDataLoader(
        dataset=testing_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=8,
    )
    retriever = LayoutRetrieverEmbedding(
        vector_store_dir=args.vector_store_dir,
        encoder_path=args.encoder_path,
        paper_encoder_name="microsoft/dit-base",
        poster_encoder_name="microsoft/dit-base",
        num_chunks=args.num_chunks,  # Number of chunks for paper pages, figures, or tabs (e.g., 8 for multi-page papers)
        device=device,
        task=args.task,
    )

    example_ids_mapper = {}

    for batch in tqdm(testing_dataloader, dynamic_ncols=True):
        with torch.no_grad():
            batch["text"] = {k: v.to(device) for k, v in batch["text"].items() if v is not None}
            batch["image"] = {k: v.to(device) for k, v in batch["image"].items()}
            batch["layout"] = {k: v.to(device) for k, v in batch["layout"].items()}
            batch["paper"] = {k: v.to(device) for k, v in batch["paper"].items()}

            if args.task == "layout2layout" or args.task == "poster2poster":
                _, query_proj = retriever.encoder(batch) # (B, 256)
            else:
                query_proj, _ = retriever.encoder(batch) # (B, 256)

            if "cuda" in device:
                query_vectors = query_proj.detach().cpu().numpy()
            else:
                query_vectors = query_proj.numpy()  # (B, 256)

        example_ids_list = retriever.retrieve_top_k(query_vector=query_vectors, top_k=MAX_K)

        assert len(batch["example_ids"]) == len(example_ids_list)
        for testing_eid, example_ids in zip(batch["example_ids"], example_ids_list):
            for top_k_idx, example_id in enumerate(example_ids):
                example_idx = example_dataset.example_id2idx[example_id]
                example = example_dataset[example_idx]["metadata"]

                save_dir = output_dir/ f"top-{top_k_idx+1}"
                save_dir.mkdir(parents=True, exist_ok=True)
                save_path = save_dir / f"{testing_eid}.json"
                save_path.write_text(
                    example.poster.layout.to_json(indent=2, ensure_ascii=False),
                )
            example_ids_mapper[testing_eid] = example_ids

    output_path = output_dir / "example_ids_lists.json"
    json.dump(
        example_ids_mapper,
        open(output_path, "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2
    )

def main():
    args = _parse_args()
    output_dir = Path(args.output_root) / f"retrieved_{args.testing_split}"
    retrieve_layouts(args, output_dir)

if __name__ == "__main__":
    main()
