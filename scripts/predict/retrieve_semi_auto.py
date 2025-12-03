import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from paper2layout.dataloader import SciPostGenMMDataLoader
from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.metrics.layout import eval_maximum_iou
from paper2layout.tasks import LayoutRetrieverEmbedding, LayoutVisualizer
from paper2layout.utils.utils import convert_xywh_to_ltrb

MAX_K = 10
random.seed(42)

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--output-root", type=Path, default="./outputs/layout", help="Path to output directory")
    parser.add_argument("--testing-split", type=str, default="test", choices=["dev", "test"], help="split of the SciPostGen")
    parser.add_argument("--vector-store-dir", type=Path, default="path/to/embeddings", help="Path to embeddings directory")
    parser.add_argument("--encoder-path", type=Path, default="path/to/model.pt", help="Path to the pre-trained paper encoder model")
    parser.add_argument("--reshaped-size", type=int, default=-1, help="Pool size for the dataset. -1 means no limit.")
    return parser.parse_args()

def compute_top_scores(gold_layout: dict, pred_layouts: list[dict], reshaped_pool_size: int = MAX_K) -> list[str]:
    _, raw_scores = eval_maximum_iou(layout_1=gold_layout, reference_layouts=pred_layouts, labels_weight=0, bboxes_weight=1)
    scores = np.array(raw_scores)
    sorted_indices = np.argsort(-scores)    # sort by score descending
    top_k_idx = sorted_indices[:reshaped_pool_size]
    return [pred_layouts[idx]["example_id"] for idx in top_k_idx]

@torch.no_grad()
def proc_paper2layout(batch: dict, retriever: LayoutRetrieverEmbedding, device: str, pool_size: int) -> list[str]:
    batch["text"] = {k: v.to(device) for k, v in batch["text"].items() if v is not None}
    batch["image"] = {k: v.to(device) for k, v in batch["image"].items()}
    batch["layout"] = {k: v.to(device) for k, v in batch["layout"].items()}
    batch["paper"] = {k: v.to(device) for k, v in batch["paper"].items()}

    query_proj, _ = retriever.encoder(batch) # (1, 256)
    query_vectors = query_proj.detach().cpu().numpy()

    example_ids = retriever.retrieve_top_k(query_vector=query_vectors, top_k=pool_size)  # list[list[str]]
    return example_ids[0]   # list[str], NOTE: batch_size=1

def retrieve_layouts(args: argparse.Namespace, output_dir: Path) -> None:
    tokenizer = "microsoft/deberta-v3-base"
    image_processor = "microsoft/dit-base"

    assert torch.cuda.is_available()
    device = "cuda"

    example_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="train",
        tokenizer=tokenizer,
        image_processor=image_processor,
        num_chunks=8,
        pool_size=-1,
        metadata_only=True,
    )
    testing_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split=args.testing_split,
        tokenizer=tokenizer,
        image_processor=image_processor,
        num_chunks=8,
        metadata_only=False,
    )
    testing_dataloader = SciPostGenMMDataLoader(
        dataset=testing_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=8,
    )
    retriever = LayoutRetrieverEmbedding(
        vector_store_dir=args.vector_store_dir,
        encoder_path=args.encoder_path,
        paper_encoder_name="microsoft/dit-base",
        poster_encoder_name="microsoft/dit-base",
        num_chunks=8,  # Number of chunks for paper pages, figures, or tabs (e.g., 8 for multi-page papers)
        device=device,
        task="paper2layout",
    )
    visualizer = LayoutVisualizer(scale_factor=0.2)

    example_ids_mapper_stage1 = {}
    example_ids_mapper_stage2 = {}

    paper2layout_total_time = 0.0
    proc_partical_layout2layout_total_time = 0.0

    train_layouts = []
    for example in example_dataset:
        example_layout_HTML = example["metadata"].poster.layout
        canvas_width, canvas_height = example_layout_HTML.canvasWidth, example_layout_HTML.canvasHeight
        train_normed_bbox =  [block.layoutStyle.bbox.normalized_bbox(width=canvas_width, height=canvas_height) for block in example_layout_HTML.layoutBlocks]
        train_labels = [block.typeId for block in example_layout_HTML.layoutBlocks]
        train_bboxes = [convert_xywh_to_ltrb(bbox) for bbox in train_normed_bbox]
        train_layouts.append({"example_id": example["metadata"].example_id, "bbox": train_bboxes, "category": train_labels})

    for batch in tqdm(testing_dataloader, dynamic_ncols=True):
        # Stage1: layout retrieval from partical layout
        test_example_id = batch["example_ids"][0]
        test_example_idx = testing_dataset.example_id2idx[test_example_id]
        test_layout_HTML = testing_dataset[test_example_idx]["metadata"].poster.layout
        canvas_width, canvas_height = test_layout_HTML.canvasWidth, test_layout_HTML.canvasHeight

        labels = [block.typeId for block in test_layout_HTML.layoutBlocks]
        bboxes = [block.layoutStyle.bbox_px for block in test_layout_HTML.layoutBlocks]
        normed_bbox =  [block.layoutStyle.bbox.normalized_bbox(width=canvas_width, height=canvas_height) for block in test_layout_HTML.layoutBlocks]
        normed_bbox = [convert_xywh_to_ltrb(bbox) for bbox in normed_bbox]

        # Stage1: drop elements
        areas = np.array([w * h for (_, _, w, h) in bboxes])
        sorted_indices = np.argsort(-areas) # sort by area descending
        drop_indices = sorted_indices[2:]
        labels = [label for idx, label in enumerate(labels) if idx not in drop_indices]
        bboxes = [bbox for idx, bbox in enumerate(bboxes) if idx not in drop_indices]
        normed_bbox = [bbox for idx, bbox in enumerate(normed_bbox) if idx not in drop_indices]

        # Stage1: visualize partical layouts
        save_dir = output_dir / "partical_layout_drop_area-top2"
        save_dir.mkdir(parents=True, exist_ok=True)
        image = visualizer(labels=labels, bboxes=bboxes, canvas_width=canvas_width, canvas_height=canvas_height)
        image.save(save_dir / f"{test_example_id}.png")

        test_layouts = {"example_id": test_example_id, "bbox": normed_bbox, "category": labels}

        start = time.perf_counter()
        top_k_example_ids: list[str] = compute_top_scores(gold_layout=test_layouts, pred_layouts=train_layouts, reshaped_pool_size=args.reshaped_size)
        end = time.perf_counter()
        proc_partical_layout2layout_total_time += end - start

        # Stage1: save reshaped layouts
        for top_k_idx, example_id in enumerate(top_k_example_ids[:MAX_K]):
            example_idx = example_dataset.example_id2idx[example_id]
            example = example_dataset[example_idx]["metadata"]

            save_dir = output_dir / "stage1_max-iou" / "retrieved_test" / f"top-{top_k_idx+1}"
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{test_example_id}.json"
            save_path.write_text(
                example.poster.layout.to_json(indent=2, ensure_ascii=False),
            )
        example_ids_mapper_stage1[test_example_id] = top_k_example_ids[:MAX_K]

        # Stage2: layout retrieval from paper
        torch.cuda.synchronize()
        start = time.perf_counter()
        retrieval_result = proc_paper2layout(batch=batch, retriever=retriever, device=device, pool_size=len(example_dataset))
        filtered_result = [eid for eid in retrieval_result if eid in top_k_example_ids]
        torch.cuda.synchronize()
        end = time.perf_counter()
        paper2layout_total_time += end - start

        for top_k_idx, example_id in enumerate(filtered_result[:MAX_K]):
            example_idx = example_dataset.example_id2idx[example_id]
            example = example_dataset[example_idx]["metadata"]

            save_dir = output_dir / "stage2_retrieved" / "retrieved_test" / f"top-{top_k_idx+1}"
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{test_example_id}.json"
            save_path.write_text(
                example.poster.layout.to_json(indent=2, ensure_ascii=False),
            )
        example_ids_mapper_stage2[test_example_id] = filtered_result[:MAX_K]

    output_path = output_dir / "inference_time.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"paper2layout_total_time: {paper2layout_total_time:.2f} seconds\n")
        f.write(f"paper2layout_avg_time: {paper2layout_total_time / len(testing_dataset):.2f} seconds per example\n")
        f.write(f"proc_partical_layout2layout_total_time: {proc_partical_layout2layout_total_time:.2f} seconds\n")
        f.write(f"proc_partical_layout2layout_avg_time: {proc_partical_layout2layout_total_time / len(testing_dataset):.2f} seconds per example\n")

    output_path = output_dir / "stage1_max-iou" / "example_ids_lists.json"
    json.dump(
        example_ids_mapper_stage1,
        open(output_path, "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2
    )

    output_path = output_dir / "stage2_retrieved" / "example_ids_lists.json"
    json.dump(
        example_ids_mapper_stage2,
        open(output_path, "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2
    )

def main():
    args = _parse_args()
    retrieve_layouts(args, Path(args.output_root))

if __name__ == "__main__":
    main()
