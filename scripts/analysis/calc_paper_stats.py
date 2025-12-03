import argparse
import json
import re
from pathlib import Path

import polars as pl

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.utils.schema import HTMLLayout, SciPostGenTextInfo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="calculate paper statistics for SciPostGen")
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--output-root", type=str, default="./outputs/statistics", help="Path to output directory")
    parser.add_argument("--split", type=str, default="train", choices=["train", "dev", "test"])
    return parser.parse_args()

def extract_layout_statistics(example_id: str, paper_layout: HTMLLayout, split: str) -> list[dict]:
    W, H = paper_layout.canvasWidth, paper_layout.canvasHeight
    rows = []

    for block in paper_layout.layoutBlocks:
        bt = block.blockType
        if bt not in ("Figure", "Table", "Caption"):
            continue

        x, y, w, h = block.layoutStyle.bbox_px
        cx = (x + 0.5 * w) / W if W else None
        cy = (y + 0.5 * h) / H if H else None

        rows.append({
            "example_id": example_id,
            "split": split,
            "block_type": bt,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "cx": cx,
            "cy": cy,
            "area": w * h,
            "aspect": (w / h) if h > 0 else None,
        })
    return rows

def extract_text_statistics(
    example_id: str,
    text_info: SciPostGenTextInfo,
    split: str
) -> list[dict]:
    rows = []

    titles = list(text_info.sectionTitles or [])
    texts  = list(text_info.sectionText  or [])
    n_sections = len(titles)

    assert len(titles) == len(texts), f"Mismatch in section titles and texts for {example_id}"
    # m = min(len(titles), len(texts))
    for idx in range(n_sections):
        text  = texts[idx]  or ""
        words = [w.lower() for w in re.findall(r"\w+", text)]
        rows.append({
            "example_id": example_id,
            "split": split,
            "section_idx": idx,
            "paper_word": len(words),
            "paper_char": len("".join(words)),
            "words": words,
        })
    return rows

def main():
    args = parse_args()
    dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split=args.split,
        pool_size=-1,
        metadata_only=True,
    )

    all_rows_text = []
    all_rows_layout = []
    for example_id in dataset.example_ids:
        metadata = dataset[dataset.example_id2idx[example_id]]["metadata"]
        all_rows_text.extend(
            extract_text_statistics(
                example_id=example_id,
                text_info=metadata.paper.textInfo,
                split=args.split,
            )
        )
        all_rows_layout.extend(
            extract_layout_statistics(
                example_id=example_id,
                paper_layout=metadata.paper.layout,
                split=args.split,
            )
        )
    df_text_per_section = pl.DataFrame(all_rows_text)
    df_text = (
        df_text_per_section.group_by(["split"])
        .agg(
            n_sections     = pl.len(),
            word_len_sum   = pl.col("paper_word").sum(),
            word_len_mean  = pl.col("paper_word").mean(),
            word_len_std   = pl.col("paper_word").std(),
            char_len_sum   = pl.col("paper_char").sum(),
            char_len_mean  = pl.col("paper_char").mean(),
            char_len_std   = pl.col("paper_char").std(),
        )
    )
    df_unique_words = (
        df_text_per_section.select(["split", "words"])
        .explode("words")
        .unique()
        .group_by(["split"])
        .agg(
            unique_words = pl.len()
        )
    )
    df_text = df_text.join(df_unique_words, on="split", how="left")


    df_layout_per_block = pl.DataFrame(all_rows_layout)
    df_layout = (
        df_layout_per_block.group_by(["split"])
        .agg(
            n_figure        = pl.when(pl.col("block_type") == "Figure").then(1).otherwise(0).sum(),
            n_table         = pl.when(pl.col("block_type") == "Table").then(1).otherwise(0).sum(),
            n_caption       = pl.when(pl.col("block_type") == "Caption").then(1).otherwise(0).sum(),
            cx_mean       = pl.col("cx").mean(),
            cx_std        = pl.col("cx").std(),
            cy_mean       = pl.col("cy").mean(),
            cy_std        = pl.col("cy").std(),
            area_mean     = pl.col("area").mean(),
            area_std      = pl.col("area").std(),
            aspect_mean   = pl.col("aspect").mean(),
            aspect_std    = pl.col("aspect").std(),
        )
    )
    df_paper = df_text.join(df_layout, on=["split"], how="right")

    df_blocktype = (
        df_layout_per_block.group_by(["split", "block_type"])
        .agg(
            n_blocks        = pl.len(),
            cx_mean         = pl.col("cx").mean(),
            cx_std          = pl.col("cx").std(),
            cy_mean         = pl.col("cy").mean(),
            cy_std          = pl.col("cy").std(),
            area_mean       = pl.col("area").mean(),
            area_std        = pl.col("area").std(),
            aspect_mean     = pl.col("aspect").mean(),
            aspect_std      = pl.col("aspect").std(),
        )
    )

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    df_paper_dict = df_paper.to_dicts()
    json.dump(df_paper_dict, open(output_root / f"paper_stats_{args.split}.json", "w"), indent=2, ensure_ascii=False)

    df_blocktype_dict = df_blocktype.to_dicts()
    json.dump(df_blocktype_dict, open(output_root / f"paper_blocktype_stats_{args.split}.json", "w"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
