import argparse
import os
import pickle
from pathlib import Path

import faiss
import numpy as np
import polars as pl
import torch
from tqdm import tqdm

from paper2layout.dataloader import SciPostGenMMDataLoader
from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.models import DualEncoder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate embeddings for the SciPostGen dataset.")
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--output-root", type=str, default="./outputs/embeddings/encoder", help="Path to output directory")
    parser.add_argument("--encoder-path", type=Path, default="path/to/model.pt", help="Path to the pre-trained paper encoder model")
    parser.add_argument("--split", type=str, default="train", choices=["train", "dev"])
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for the dataloader")
    parser.add_argument(
        "--task", type=str, default="paper2layout", choices=["paper2layout", "paper2layout", "figure2layout", "table2layout", "figure2poster", "table2poster"],
    )
    parser.add_argument("--num-chunks", type=int, default=8, help="Number of chunks for paper pages, figures, or tabs (e.g., 8 for multi-page papers)")
    parser.add_argument("--train-pool-size", type=int, default=-1, help="Pool size for the dataset. -1 means no limit.")
    return parser.parse_args()

def make_vector_store_from_layouts(example_ids: list[str], vectors: np.ndarray, mean_vector: np.ndarray, output_dir: Path):

    # centering
    vectors -= mean_vector
    faiss.normalize_L2(vectors) # l2 normalization
    dim = vectors.shape[1]

    index = faiss.IndexFlatIP(dim)  # inner product = cosine sim (after normalization)
    index.add(vectors)
    faiss.write_index(index, str(output_dir / "vectors.faiss"))
    with open(output_dir / "vectors.pkl", "wb") as f:
        pickle.dump(example_ids, f)

def main():
    args = parse_args()
    dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split=args.split,
        tokenizer="microsoft/deberta-v3-base",
        image_processor="microsoft/dit-base",
        num_chunks=args.num_chunks,
        pool_size=args.train_pool_size,
        metadata_only=False,
    )
    dataloader = SciPostGenMMDataLoader(
        dataset=dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=16,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DualEncoder(
        paper_encoder_name="microsoft/dit-base",
        poster_encoder_name="microsoft/dit-base",
        num_chunks=args.num_chunks,  # Number of chunks for paper pages, figures, or tabs (e.g., 8 for multi-page papers)
        proj_dim=256,
        paper_type="documents" if args.task in ["paper2layout", "paper2layout"] else ("figures" if args.task in ["figure2layout", "figure2poster"] else "tables"),
        poster_type="layout" if args.task in ["paper2layout", "figure2layout", "table2layout"] else "canvas",
    )
    model.eval()
    model.to(device)
    model.load_state_dict(torch.load(args.encoder_path, map_location=device), strict=True)

    output_dir = Path(args.output_root) / f"{args.task}_{args.split}"
    os.makedirs(output_dir, exist_ok=True)
    paper_vector = {}
    layout_vector = {}

    with torch.no_grad():
        for batch in tqdm(dataloader, total=len(dataloader), dynamic_ncols=True):
            example_ids = batch["example_ids"]

            batch["text"] = {k: v.to(device) for k, v in batch["text"].items() if v is not None}
            batch["image"] = {k: v.to(device) for k, v in batch["image"].items()}
            batch["layout"] = {k: v.to(device) for k, v in batch["layout"].items()}
            batch["paper"] = {k: v.to(device) for k, v in batch["paper"].items()}

            proj_paper, proj_layout = model(batch)  # (1, 256), (1, 256)

            paper_vector_batch = proj_paper.cpu().numpy()               # (B, 256)
            layout_vector_batch = proj_layout.cpu().detach().numpy()    # (B, 256)
            for example_id, layout_vec, paper_vec in zip(example_ids, layout_vector_batch, paper_vector_batch):
                layout_vector[example_id] = layout_vec
                paper_vector[example_id] = paper_vec

    # save mean vectors
    example_ids = list(layout_vector.keys())
    layout_raw_vector = np.stack([layout_vector[example_id] for example_id in example_ids]).astype("float32")
    layout_mean_vector = np.mean(layout_raw_vector, axis=0, keepdims=True)    # (1, 256)
    np.save(output_dir / "layout_mean_vector.npy", layout_mean_vector)

    paper_raw_vector = np.stack([paper_vector[example_id] for example_id in example_ids]).astype("float32")
    paper_mean_vector = np.mean(paper_raw_vector, axis=0, keepdims=True)    # (1, 256)
    np.save(output_dir / "paper_mean_vector.npy", paper_mean_vector)

    print(f"Generated {len(layout_vector)} / {len(dataset)} vectors.")
    make_vector_store_from_layouts(example_ids=example_ids, vectors=layout_raw_vector, mean_vector=layout_mean_vector, output_dir=output_dir)

if __name__ == "__main__":
    main()
