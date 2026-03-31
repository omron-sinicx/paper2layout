import argparse
import json
import subprocess
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import DeiTImageProcessor

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.tasks import LayoutRetrieverEmbedding

MAX_K = 3
VALID_SUFFIXES = {".png", ".jpg", ".jpeg"}
PDF_SUFFIX = ".pdf"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--paper-input-dir", type=Path, default="./demo/paper_input", help="Path to input paper image/PDF directory")
    parser.add_argument("--output-root", type=Path, default="./demo/poster_output", help="Path to output directory")
    parser.add_argument("--vector-store-dir", type=Path, default="path/to/embeddings", help="Path to embeddings directory")
    parser.add_argument("--encoder-path", type=Path, default="path/to/model.pt", help="Path to the pre-trained paper encoder model")
    parser.add_argument("--task", type=str, default="paper2layout", choices=["paper2layout", "figure2layout", "table2layout", "figure2poster", "table2poster"])
    parser.add_argument("--num-chunks", type=int, default=8, help="Number of chunks for paper pages, figures, or tabs (e.g., 8 for multi-page papers)")
    parser.add_argument("--top-k", type=int, default=MAX_K, help="Number of retrieved layouts per query")
    return parser.parse_args()


def _render_pdf_to_jpgs(pdf_path: Path, save_dir: Path, num_chunks: int) -> list[Path]:
    save_dir.mkdir(parents=True, exist_ok=True)

    # PyMuPDF (fitz)
    fitz_error = None
    try:
        import fitz  # type: ignore

        with fitz.open(str(pdf_path)) as doc:
            num_pages = min(num_chunks, doc.page_count)
            rendered_paths = []
            for page_idx in range(num_pages):
                page = doc.load_page(page_idx)
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                out_path = save_dir / f"{page_idx:02d}.jpg"
                pix.save(str(out_path))
                rendered_paths.append(out_path)
            if rendered_paths:
                return rendered_paths
    except Exception as e:
        fitz_error = e

    # pypdfium2
    pdfium_error = None
    try:
        import pypdfium2 as pdfium  # type: ignore

        doc = pdfium.PdfDocument(str(pdf_path))
        num_pages = min(num_chunks, len(doc))
        rendered_paths = []
        for page_idx in range(num_pages):
            page = doc[page_idx]
            pil_image = page.render(scale=2).to_pil().convert("RGB")
            out_path = save_dir / f"{page_idx:02d}.jpg"
            pil_image.save(out_path, format="JPEG", quality=95)
            rendered_paths.append(out_path)
        if rendered_paths:
            return rendered_paths
    except Exception as e:
        pdfium_error = e

    # pdftoppm
    try:
        prefix = save_dir / "page"
        cmd = [
            "pdftoppm",
            "-jpeg",
            "-f",
            "1",
            "-l",
            str(num_chunks),
            str(pdf_path),
            str(prefix),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        rendered_paths = sorted(save_dir.glob("page-*.jpg"))
        if rendered_paths:
            return rendered_paths[:num_chunks]
    except Exception as e:
        raise RuntimeError(
            "Failed to convert PDF to JPG. Install one of: PyMuPDF (fitz), pypdfium2, or pdftoppm."
        ) from e

    raise RuntimeError(
        f"Failed to convert PDF to JPG for {pdf_path}. fitz_error={fitz_error}, pypdfium2_error={pdfium_error}"
    )


def _load_query_groups(
    paper_input_dir: Path,
    converted_pdf_root: Path,
    num_chunks: int,
) -> list[tuple[str, list[Path]]]:
    if not paper_input_dir.exists():
        raise FileNotFoundError(f"paper-input-dir does not exist: {paper_input_dir}")

    child_dirs = sorted([p for p in paper_input_dir.iterdir() if p.is_dir()])

    if child_dirs:
        groups = []
        for d in child_dirs:
            pdf_paths = sorted([p for p in d.iterdir() if p.suffix.lower() == PDF_SUFFIX])
            if pdf_paths:
                image_paths = _render_pdf_to_jpgs(
                    pdf_path=pdf_paths[0],
                    save_dir=converted_pdf_root / d.name,
                    num_chunks=num_chunks,
                )
            else:
                image_paths = sorted([p for p in d.iterdir() if p.suffix.lower() in VALID_SUFFIXES])
            if not image_paths:
                continue
            groups.append((d.name, image_paths))
        return groups

    pdf_paths = sorted([p for p in paper_input_dir.iterdir() if p.suffix.lower() == PDF_SUFFIX])
    if pdf_paths:
        groups = []
        for pdf_path in pdf_paths:
            query_id = pdf_path.stem
            image_paths = _render_pdf_to_jpgs(
                pdf_path=pdf_path,
                save_dir=converted_pdf_root / query_id,
                num_chunks=num_chunks,
            )
            groups.append((query_id, image_paths))
        return groups

    image_paths = sorted([p for p in paper_input_dir.iterdir() if p.suffix.lower() in VALID_SUFFIXES])
    if not image_paths:
        return []
    return [(paper_input_dir.name, image_paths)]


def _to_paper_tensor(image_paths: list[Path], image_processor: DeiTImageProcessor, num_chunks: int, device: str) -> torch.Tensor:
    processed = []
    for path in image_paths[:num_chunks]:
        with Image.open(path) as image:
            if image.mode == "P":
                image = image.convert("RGBA").convert("RGB")
            else:
                image = image.convert("RGB")
            processed.append(image_processor(image, return_tensors="pt")["pixel_values"].squeeze(0))

    if len(processed) == 0:
        raise ValueError("No valid image chunks were found for a query.")

    while len(processed) < num_chunks:
        processed.append(torch.zeros_like(processed[0], dtype=torch.float32))

    return torch.stack(processed, dim=0).to(device)


def _encode_query(paper_tensor: torch.Tensor, retriever: LayoutRetrieverEmbedding) -> torch.Tensor:
    with torch.no_grad():
        paper_embeddings = retriever.encoder.paper_encoder(pixel_values=paper_tensor)
        query_proj = retriever.encoder.paper_projection(paper_embeddings)
    return query_proj


def run_demo(args: argparse.Namespace) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    output_dir = Path(args.output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_json_dir = output_dir / "json"
    output_json_dir.mkdir(parents=True, exist_ok=True)
    converted_pdf_root = output_dir / "_converted_paper_pages"

    query_groups = _load_query_groups(
        paper_input_dir=args.paper_input_dir,
        converted_pdf_root=converted_pdf_root,
        num_chunks=args.num_chunks,
    )
    if not query_groups:
        raise ValueError(f"No PDF/images found in {args.paper_input_dir}. Supported: ['.pdf', {sorted(VALID_SUFFIXES)}]")

    image_processor = DeiTImageProcessor.from_pretrained("microsoft/dit-base")

    retriever = LayoutRetrieverEmbedding(
        vector_store_dir=args.vector_store_dir,
        encoder_path=args.encoder_path,
        paper_encoder_name="microsoft/dit-base",
        poster_encoder_name="microsoft/dit-base",
        num_chunks=args.num_chunks,
        device=device,
        task=args.task,
    )

    example_dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="train",
        tokenizer="microsoft/deberta-v3-base",
        image_processor="microsoft/dit-base",
        num_chunks=args.num_chunks,
        metadata_only=True,
    )

    example_ids_mapper = {}

    for query_id, image_paths in tqdm(query_groups, dynamic_ncols=True):
        paper_tensor = _to_paper_tensor(
            image_paths=image_paths,
            image_processor=image_processor,
            num_chunks=args.num_chunks,
            device=device,
        )

        query_proj = _encode_query(paper_tensor=paper_tensor, retriever=retriever)
        query_vector = query_proj.detach().cpu().numpy()

        example_ids = retriever.retrieve_top_k(query_vector=query_vector, top_k=args.top_k)[0]

        for top_k_idx, example_id in enumerate(example_ids):
            example_idx = example_dataset.example_id2idx[example_id]
            example = example_dataset[example_idx]["metadata"]

            save_dir = output_json_dir / f"top-{top_k_idx + 1}"
            save_dir.mkdir(parents=True, exist_ok=True)
            save_path = save_dir / f"{query_id}.json"
            save_path.write_text(example.poster.layout.to_json(indent=2, ensure_ascii=False))

        example_ids_mapper[query_id] = example_ids

    output_path = output_json_dir / "example_ids_lists.json"
    json.dump(
        example_ids_mapper,
        open(output_path, "w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2,
    )


def main() -> None:
    args = _parse_args()
    run_demo(args)


if __name__ == "__main__":
    main()
