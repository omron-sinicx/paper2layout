import argparse
import json
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import polars as pl

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.utils.schema import HTMLLayout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="calculate poster statistics for SciPostGen")
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--output-root", type=str, default="./outputs/statistics", help="Path to output directory")
    parser.add_argument("--split", type=str, default="train", choices=["train", "dev", "test"])
    return parser.parse_args()

def plot_blocktype_piechart(df_blocktype: pl.DataFrame, split: str, output_root: Path) -> None:
    # color palette for pie chart
    block_type_order = [
        "Title", "Author Info", "Section", "Figure", "Table", "Text", "List", "Caption"
    ]
    soft_colors = [
        "#fbc7d0", "#66c2a5", "#e4d6ae","#b1dedb",
        "#b2dbf8", "#bbe0af", "#e5c494", "#f6c3fc"
    ]
    color_discrete_map = dict(zip(block_type_order, soft_colors))

    # round percentages and adjust the last item to ensure they sum to 100%
    total_blocks = df_blocktype["n_blocks"].sum()
    df_blocktype = df_blocktype.with_columns([
        (pl.col("n_blocks") / total_blocks * 100).alias("raw_percent")
    ])
    rounded_percentages = df_blocktype["raw_percent"].to_list()
    rounded_percentages = [round(p, 1) for p in rounded_percentages]

    # Ensure the percentages sum to 100%
    delta = 100.0 - sum(rounded_percentages)
    rounded_percentages[-1] += delta
    df_blocktype = df_blocktype.with_columns([
        pl.Series(name="percent_label", values=rounded_percentages)
    ])

    # Create a label with the block type and its percentage
    # df_blocktype = df_blocktype.with_columns([
    #     pl.struct(["block_type", "percent_label"])
    #     .map_elements(
    #         lambda x: f"{x['block_type']} ({x['percent_label']:.1f}%)",
    #         return_dtype=pl.String
    #     )
    #     .alias("label_text")
    # ])
    df_blocktype = df_blocktype.with_columns([
        pl.struct(["block_type", "percent_label"])
        .map_elements(
            lambda x: f"{x['percent_label']:.1f}%",
            return_dtype=pl.String
        )
        .alias("label_text")
    ])

    df = df_blocktype.filter(pl.col("split") == split).select(["label_text", "n_blocks", "block_type"])
    df_pd = df.to_pandas()
    df_pd["block_type"] = pd.Categorical(df_pd["block_type"], categories=block_type_order, ordered=True)
    df_pd = df_pd.sort_values("block_type")

    fig = px.pie(
        df_pd,
        names="label_text",
        values="n_blocks",
        hole=0.45,
        color="block_type",
        color_discrete_map=color_discrete_map,
        # category_orders={
        #     "block_type": block_type_order
        # }
    )

    fig.update_traces(
        sort=False,
        direction="clockwise",
        textinfo="label",
        textfont=dict(size=30, color="black"),
    )
    fig.update_layout(
        showlegend=False,
        # title_font=dict(size=22, family="Arial", color="black"),
        width=800,
        height=800,
        # margin=dict(l=40, r=40, t=80, b=40),
        annotations=[dict(
            text=f"{total_blocks:,} blocks<br>({'valid' if split == 'dev' else split} split)",
            x=0.5, y=0.5,
            font=dict(size=34, family="M PLUS 1p", color="black"),
            showarrow=False,
            align="center",
        )],
    )
    fig.write_image(output_root / f"poster_blocktype_distribution_{split}.png")

def plot_blocktype_stacked_bar(df_blocktype: pl.DataFrame, split: str, output_root: Path) -> None:
    block_type_order = [
        "Title", "Author Info", "Section", "Figure", "Table", "Text", "List", "Caption"
    ]
    soft_colors = [
        "#fbc7d0", "#66c2a5", "#e4d6ae", "#b1dedb",
        "#b2dbf8", "#bbe0af", "#e5c494", "#f6c3fc"
    ]
    color_discrete_map = dict(zip(block_type_order, soft_colors))

    df_split = (
        df_blocktype
        .filter(pl.col("split") == split)
        .select(["block_type", "n_blocks"])
    )
    total_blocks = df_split["n_blocks"].sum()

    df_split = df_split.with_columns((pl.col("n_blocks") / total_blocks * 100).alias("raw_percent"))
    perc = [round(p, 1) for p in df_split["raw_percent"].to_list()]
    delta = 100.0 - sum(perc)
    if len(perc) > 0:
        perc[-1] += delta
    df_split = df_split.with_columns(pl.Series(name="percent", values=perc))

    df_pd = df_split.to_pandas()
    df_pd["block_type"] = pd.Categorical(df_pd["block_type"], categories=block_type_order, ordered=True)
    df_pd = df_pd.sort_values("block_type")

    df_pd["dummy"] = "composition"

    fig = px.bar(
        df_pd,
        x="percent",
        y="dummy",
        orientation="h",
        color="block_type",
        color_discrete_map=color_discrete_map,
        text=df_pd["percent"].map(lambda p: f"{p:.1f}%"),
    )

    fig.update_traces(
        textposition="auto",  # ← outside→autoに変更
        insidetextanchor="middle",  # ← 追加: テキストをバー中央に固定
        textfont=dict(size=20, color="black"),
        hovertemplate="%{customdata}: %{x:.1f}%",
        customdata=df_pd["block_type"]
    )

    fig.update_layout(
        barmode="stack",
        showlegend=True,
        width=1100,
        height=250,
        margin=dict(l=40, r=40, t=80, b=40),
        xaxis=dict(showticklabels=False,title=None),
        yaxis=dict(showticklabels=False, title=None),
        legend=dict(orientation="h", y=-0.35),
        title=dict(
            text=f"Poster Block-Type Composition ({'valid' if split == 'dev' else split} split, total {total_blocks:,} blocks)",
            font=dict(size=22)
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    fig.write_image(
        output_root / f"poster_blocktype_distribution_stackedbar_{split}.png",
        scale=4
    )

def plot_blocktype_per_conference(df_layout: pl.DataFrame, split: str, output_root: Path) -> None:
    # export conference name
    df_layout = df_layout.with_columns(
        df_layout["example_id"].str.extract(r"^(cvpr|iclr|icml|neurips)", 1).alias("conference")
    )

    # count example_id × block_type
    elem_counts = (
        df_layout.group_by(["conference", "example_id", "block_type"])
        .agg(pl.count().alias("num_blocks"))
    )
    # total counts
    elem_totals = (
        df_layout.group_by(["conference", "example_id"])
        .agg(pl.count().alias("num_blocks"))
        .with_columns(pl.lit("Total").alias("block_type"))
        .select(["conference", "example_id", "block_type", "num_blocks"])
    )

    target_blocks = ["Section", "Text", "Figure", "Table", "Total"]
    elem_all = pl.concat([elem_counts, elem_totals])
    elem_all = elem_all.filter(pl.col("block_type").is_in(target_blocks)).to_pandas()

    for bt in target_blocks:
        fig = px.histogram(
            elem_all[elem_all["block_type"] == bt],
            x="num_blocks",
            facet_col="conference", facet_col_wrap=2,
            opacity=0.7,
            title=f"Distribution of {bt} block counts per conference"
        )
        fig.write_image(output_root / f"poster_{bt.lower()}_blocks_{split}.pdf")

def extract_layout_statistics(example_id: str, poster_layout: HTMLLayout, split: str) -> list[dict]:
    W, H = poster_layout.canvasWidth, poster_layout.canvasHeight
    rows = []

    for block in poster_layout.layoutBlocks:
        x, y, w, h = block.layoutStyle.bbox_px
        cx = (x + 0.5 * w) / W
        cy = (y + 0.5 * h) / H

        contents = block.contents or ""
        # Normalize contents, removing non-alphabetic characters and converting to lowercase
        words = [w.lower() for w in re.findall(r"\w+", contents)]
        word_len = len(words)
        char_len = len("".join(words))

        rows.append({
            "example_id": example_id,
            "split": split,
            "block_type": block.blockType,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "cx": cx,
            "cy": cy,
            "area": w * h,
            "aspect": w / h if h > 0 else None,
            "char_len": char_len,
            "word_len": word_len,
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

    all_rows_layout = []
    for example_id in dataset.example_ids:
        metadata = dataset[dataset.example_id2idx[example_id]]["metadata"]
        all_rows_layout.extend(
            extract_layout_statistics(
                example_id=example_id,
                poster_layout=metadata.poster.layout,
                split=args.split,
            )
        )
    df_layout = pl.DataFrame(all_rows_layout)
    df_poster = (
        df_layout.group_by(["split"])
        .agg(
            n_blocks        = pl.len(),
            word_len_sum    = pl.col("word_len").sum(),
            word_len_mean   = pl.col("word_len").mean(),
            word_len_std    = pl.col("word_len").std(),
            char_len_sum    = pl.col("char_len").sum(),
            char_len_mean   = pl.col("char_len").mean(),
            char_len_std    = pl.col("char_len").std(),
            n_title         = pl.when(pl.col("block_type") == "Title").then(1).otherwise(0).sum(),
            n_section       = pl.when(pl.col("block_type") == "Section").then(1).otherwise(0).sum(),
            n_authors       = pl.when(pl.col("block_type") == "Author Info").then(1).otherwise(0).sum(),
            n_text          = pl.when(pl.col("block_type") == "Text").then(1).otherwise(0).sum(),
            n_figure        = pl.when(pl.col("block_type") == "Figure").then(1).otherwise(0).sum(),
            n_table         = pl.when(pl.col("block_type") == "Table").then(1).otherwise(0).sum(),
            n_caption       = pl.when(pl.col("block_type") == "Caption").then(1).otherwise(0).sum(),
            n_list          = pl.when(pl.col("block_type") == "List").then(1).otherwise(0).sum(),
            n_unknown       = pl.when(pl.col("block_type") == "Unknown").then(1).otherwise(0).sum(),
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
    df_unique_words = (
        df_layout.select(["split", "words"])
        .explode("words")  # list[str] -> str に展開
        .unique()
        .group_by("split")
        .agg(
            unique_words = pl.len()
        )
    )
    df_poster = df_poster.join(df_unique_words, on="split", how="left")

    df_blocktype = (
        df_layout.group_by(["split", "block_type"])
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
            word_len_mean  = pl.col("word_len").mean(),
            word_len_std   = pl.col("word_len").std(),
            char_len_mean   = pl.col("char_len").mean(),
            char_len_std    = pl.col("char_len").std(),
        )
    )
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    df_poster_dict = df_poster.to_dicts()
    json.dump(df_poster_dict, open(output_root / f"poster_stats_{args.split}.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    df_blocktype_dict = df_blocktype.to_dicts()
    json.dump(df_blocktype_dict, open(output_root / f"poster_blocktype_stats_{args.split}.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # plot_blocktype_per_conference(df_layout, args.split, output_root)
    # plot_blocktype_piechart(df_blocktype, args.split, output_root)
    plot_blocktype_stacked_bar(df_blocktype, args.split, output_root)

if __name__ == "__main__":
    main()
