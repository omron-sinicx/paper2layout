import argparse
from pathlib import Path

import numpy as np
import plotly.express as px
import scipy
from tqdm import tqdm

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.tasks.layoutprompter.utils import (
    convert_paper_to_stats_vector,
    convert_poster_to_stats_vector,
)
from paper2layout.utils.schema import HTMLLayout, SciPostGenTextInfo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="calculate correlation between paper and layout statistics")
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen")
    parser.add_argument("--output-root", type=str, default="./outputs/analysis", help="Path to output directory")
    return parser.parse_args()

def compute_corr(stats1: np.ndarray, stats2: np.ndarray, method="spearman"):
    assert stats1.shape[0] == stats2.shape[0]

    n_stats1 = stats1.shape[1]
    n_stats2 = stats2.shape[1]
    corr_cross = np.zeros((n_stats1, n_stats2))

    for i in range(n_stats1):
        for j in range(n_stats2):
            if method == "spearman":
                corr = scipy.stats.spearmanr(stats1[:, i], stats2[:, j]).correlation
            elif method == "pearson":
                corr = scipy.stats.pearsonr(stats1[:, i], stats2[:, j]).correlation
            else:
                raise ValueError("method must be 'spearman' or 'pearson'")
            corr_cross[i, j] = corr
    return corr_cross

def compute_correlation_matrix(dataset: SciPostGenMMDataset):
    paper_stats, layout_stats = [], []
    for example in tqdm(dataset):
        metadata = example["metadata"]
        paper_text_info: SciPostGenTextInfo = metadata.paper.textInfo
        paper_layout: HTMLLayout = metadata.paper.layout
        poster_layout: HTMLLayout = metadata.poster.layout

        paper_vec = convert_paper_to_stats_vector(
            text_info=paper_text_info,
            layout=paper_layout,
            include_bbox_stats=True
        )
        layout_vec = convert_poster_to_stats_vector(
            canvas_width=poster_layout.canvasWidth,
            canvas_height=poster_layout.canvasHeight,
            layout=poster_layout,
            include_bbox_stats=True
        )

        paper_stats.append(paper_vec)
        layout_stats.append(layout_vec)

    paper_stats = np.stack(paper_stats)
    layout_stats = np.stack(layout_stats)

    # compute correlation
    corr_pl = compute_corr(paper_stats, layout_stats, method="spearman")
    corr_ll = compute_corr(layout_stats, layout_stats, method="spearman")

    # mask diagonal and upper triangle
    mask = np.triu_indices_from(corr_ll, k=1)
    np.fill_diagonal(corr_ll, np.nan)
    corr_ll[mask] = np.nan
    return corr_pl, corr_ll

def visualize_correlation(
    corr_matrix: np.ndarray,
    label_x: list[str],
    label_y: list[str],
    output_path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    size: tuple[int, int] = (750, 600),
    bar_length: float = 0.9
):
    """Save correlation heatmap"""
    fig = px.imshow(
        corr_matrix,
        x=label_x,
        y=label_y,
        color_continuous_scale="BrBG",
        text_auto=".2f",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig.update_traces(
        zsmooth="best",
        textfont=dict(size=14)
    )
    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor="center",
            y=0.92,
            yanchor="bottom",
            font=dict(
                size=28,
                color="black",
            )
        ),
        xaxis_title=dict(text=xlabel, font=dict(size=22)),
        yaxis_title=dict(text=ylabel, font=dict(size=22)),
        xaxis=dict(tickangle=50, tickfont=dict(size=16)),
        yaxis=dict(tickangle=0, tickfont=dict(size=16)),
        width=size[0],
        height=size[1],
        plot_bgcolor="white",
        coloraxis_colorbar=dict(
            title=dict(
                side="right",
            ),
            tickfont=dict(size=16),
            thickness=22,
            len=bar_length,
            x=1.0,
            y=0.5
        ),
    )

    # make sure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # save as static image
    fig.write_image(str(output_path), scale=2, format="pdf")

if __name__ == "__main__":
    args = parse_args()
    dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split="test",
        pool_size=-1,
        metadata_only=True
    )

    corr_pl, corr_ll = compute_correlation_matrix(dataset)

    paper_labels = [
        "Section count",
        "Total characters",
        "Avg. char. / section",
        "Std. char. / section",
        "Max. char. / section",
        "Fig. count",
        "Fig. area sum", # sum of area (w*h)
        "Tab. count",
        "Tab. area sum",
    ]
    layout_labels = [
        "Section count",
        "Section area sum",
        "Text/List count",
        "Text/List area sum",
        "Fig. count",
        "Fig. area sum",
        "Tab. count",
        "Tab. area sum",
        "Caption count",
        "Caption area sum",
    ]
    output_path = Path(args.output_root) / "correlation_matrix_paper-layout.pdf"
    visualize_correlation(
        corr_matrix=corr_pl,
        label_x=layout_labels,
        label_y=paper_labels,
        output_path=output_path,
        title="Spearman's ρ between Paper and Layout Features",
        xlabel="Layout Features",
        ylabel="Paper Features",
        size=(850, 650),
        bar_length=0.9
    )

    output_path = Path(args.output_root) / "correlation_matrix_layout-layout.pdf"
    visualize_correlation(
        corr_matrix=corr_ll[1:, :-1],
        label_x=layout_labels[:-1],
        label_y=layout_labels[1:],
        output_path=output_path,
        title="Spearman's ρ between Layout Features",
        xlabel="Layout Features",
        ylabel="Layout Features",
        size=(800, 625),
        bar_length=0.925
    )
