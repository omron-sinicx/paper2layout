import argparse
import json
from pathlib import Path
from typing import Callable, Union

from PIL import Image

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.metrics.layout import eval_count_stats, eval_ltsim, eval_mean_iou
from paper2layout.tasks import LayoutVisualizer
from paper2layout.utils.schema import HTMLLayout
from paper2layout.utils.utils import convert_xywh_to_ltrb


def render_gold_layout(gold_layout: HTMLLayout, visualizer: LayoutVisualizer) -> Image:
    canvas_width, canvas_height = int(gold_layout.canvasWidth), int(gold_layout.canvasHeight)
    labels = [block.typeId for block in gold_layout.layoutBlocks]
    bboxes = [block.layoutStyle.bbox_px for block in gold_layout.layoutBlocks]
    return visualizer(labels=labels, bboxes=bboxes, canvas_width=canvas_width, canvas_height=canvas_height)

def render_pred_layouts(gold_layout: HTMLLayout, pred_layout: HTMLLayout, visualizer: LayoutVisualizer) -> Image:
    canvas_width_gold, canvas_height_gold = int(gold_layout.canvasWidth), int(gold_layout.canvasHeight)
    canvas_width_pred, canvas_height_pred = int(pred_layout.canvasWidth), int(pred_layout.canvasHeight)

    scale_x = canvas_width_gold / canvas_width_pred
    scale_y = canvas_height_gold / canvas_height_pred
    for block in pred_layout.layoutBlocks:
        block.layoutStyle.bbox = block.layoutStyle.bbox.rescale(
            scale_x=scale_x,
            scale_y=scale_y,
        )
    labels = [block.typeId for block in pred_layout.layoutBlocks]
    bboxes = [block.layoutStyle.bbox_px for block in pred_layout.layoutBlocks]
    return visualizer(labels=labels, bboxes=bboxes, canvas_width=canvas_width_gold, canvas_height=canvas_height_gold)

def evaluate_layouts(gold_layout: HTMLLayout, pred_layout: HTMLLayout, metrics: Callable) -> float:
    canvas_width_gold, canvas_height_gold = int(gold_layout.canvasWidth), int(gold_layout.canvasHeight)
    canvas_width_pred, canvas_height_pred = int(pred_layout.canvasWidth), int(pred_layout.canvasHeight)

    gold_normed_bbox_xywh = [block.layoutStyle.bbox.normalized_bbox(width=canvas_width_gold, height=canvas_height_gold) for block in gold_layout.layoutBlocks]
    pred_normed_bbox_xywh = [block.layoutStyle.bbox.normalized_bbox(width=canvas_width_pred, height=canvas_height_pred) for block in pred_layout.layoutBlocks]

    gold_ltrb_bbox = [convert_xywh_to_ltrb(bbox) for bbox in gold_normed_bbox_xywh]
    pred_ltrb_bbox = [convert_xywh_to_ltrb(bbox) for bbox in pred_normed_bbox_xywh]

    gold_label = [block.typeId for block in gold_layout.layoutBlocks]
    pred_label = [block.typeId for block in pred_layout.layoutBlocks]

    metric_name = metrics.__name__
    if metric_name == "eval_count_stats":
        return metrics([gold_label], [pred_label])
    else:
        return metrics([pred_ltrb_bbox], [gold_ltrb_bbox], [pred_label], [gold_label])

def generate_html_results(
    results: Union[list[tuple[str, float, Path, Path]], list[tuple[str, float, float, Path, Path]]],  # (example_id, score (or mean, std), pred_path, gold_path)
    output_path: Path,
    title: str,
):
    html_content = f"""<html><head><title>{title}</title></head>
    <body>
    <h1>{title}</h1>
    <style>
        img {{ border: 1px solid #ccc; margin: 5px; }}
        .pair {{ display: flex; gap: 20px; align-items: center; }}
    </style>
    <ul>
    """
    if len(results[0]) == 4:
        for example_id, score, pred_path, gold_path in results:
            # images/example_id_{pred|gold}.png
            pred_img_url = f"images/{pred_path.name}"
            gold_img_url = f"images/{gold_path.name}"

            html_content += f"<li><b> {example_id} - Score: {score:.4f}</b><br>\n"
            html_content += "<div class='pair'>\n"
            html_content += f"<div><div style='text-align:center;'>Predicted {pred_path.name} </div><img src='{pred_img_url}' width='400' loading='lazy' decoding='async' alt=''></div>\n"
            html_content += f"<div><div style='text-align:center;'>Gold {gold_path.name} </div><img src='{gold_img_url}' width='400' loading='lazy' decoding='async' alt=''></div>\n"
            html_content += "</div></li>\n"
    else:
        for example_id, mean, std, pred_path, gold_path in results:
            # images/example_id_{pred|gold}.png
            pred_img_url = f"images/{pred_path.name}"
            gold_img_url = f"images/{gold_path.name}"

            html_content += f"<li><b> {example_id} - Mean: {mean:.4f}, Std: {std:.4f}</b><br>\n"
            html_content += "<div class='pair'>\n"
            html_content += f"<div><div style='text-align:center;'>Predicted {pred_path.name} </div><img src='{pred_img_url}' width='400' loading='lazy' decoding='async' alt=''></div>\n"
            html_content += f"<div><div style='text-align:center;'>Gold {gold_path.name} </div><img src='{gold_img_url}' width='400' loading='lazy' decoding='async' alt=''></div>\n"
            html_content += "</div></li>\n"

    html_content += "</ul></body></html>"
    output_path.write_text(html_content, encoding="utf-8")
    print(f"Saved HTML to {output_path}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize layout generation results.")
    parser.add_argument("--dataset-root", type=Path, default="/datasets/scipostgen", help="Path to root directory of ScipostGen/ScipostLayout")
    parser.add_argument("--topks", type=int, nargs="+", default=[1, 2, 3], help="Top-k values to visualize.")
    parser.add_argument("--exp-dir", type=Path, default="path/to/outputs/layout", help="Path to output directory. e.g.) ./outputs/layout")
    parser.add_argument("--mapper-name", type=str, default="example_ids_lists", help="Name of the example ID mapper file.")
    parser.add_argument("--split", type=str, default="test", choices=["dev", "test"], help="Split of the SciPostGen dataset to visualize.")
    parser.add_argument("--scale-factor", type=float, default=0.2, help="Scale factor for the layout visualization.")
    return parser.parse_args()

def process(args: argparse.Namespace, dataset: SciPostGenMMDataset, visualizer: LayoutVisualizer, topk: int = 1):
    # input/output dirs
    layout_dir = Path(args.exp_dir) / f"top-{topk}"
    output_root = layout_dir / "visualize"
    output_image_dir = output_root / "images"
    output_image_dir.mkdir(parents=True, exist_ok=True)

    # load train example mapper
    mapper_path = Path(args.exp_dir) / args.mapper_name
    if mapper_path.exists():
        example_id_mapper = json.load(open(mapper_path, "r", encoding="utf-8"))
    else:
        # dummy mapper for generated layouts
        example_id_mapper = {example["example_id"]: [example["example_id"]] * topk for example in dataset}

    # load the layout files
    layout_paths = list(layout_dir.glob("*.json"))
    assert layout_paths, "No layout files found in the specified directory."
    predicted_layouts: dict[str, HTMLLayout] = {}
    for layout_path in layout_paths:
        predicted_layouts[layout_path.stem] = HTMLLayout.from_json(
            layout_path.read_text(encoding="utf-8")
        )

    results_mean_iou = []
    results_ltsim = []
    results_tc = []

    # assert len(predicted_layouts) == len(dataset), f"Mismatch between dataset size and number of predicted layouts."
    for idx, example_id in enumerate(dataset.example_ids):
        if example_id not in predicted_layouts:
            continue
        if example_id not in example_id_mapper:
            continue
        example = dataset[dataset.example_id2idx[example_id]]["metadata"]
        gold_layout = example.poster.layout
        predicted_layout = predicted_layouts[example.example_id]

        # evaluate metrics
        mean_iou_score = evaluate_layouts(gold_layout, predicted_layout, metrics=eval_mean_iou)
        ltsim_score = evaluate_layouts(gold_layout, predicted_layout, metrics=eval_ltsim)
        count_mean, count_std = evaluate_layouts(gold_layout, predicted_layout, metrics=eval_count_stats)

        # render and save the layout images
        pred_eid = example_id_mapper[example.example_id][topk - 1]  # Get the top-k example ID
        pred_path = output_image_dir / f"{pred_eid}_pred.png"
        pred_image = render_pred_layouts(gold_layout, predicted_layout, visualizer)
        pred_image.save(pred_path)

        gold_path = output_image_dir / f"{example.example_id}_gold.png"
        gold_image = render_gold_layout(gold_layout, visualizer)
        gold_image.save(gold_path)

        results_mean_iou.append((example.example_id, mean_iou_score, pred_path, gold_path))
        results_ltsim.append((example.example_id, ltsim_score, pred_path, gold_path))
        results_tc.append((example.example_id, count_mean, count_std, pred_path, gold_path))

    # sort results by scores
    results_mean_iou.sort(key=lambda x: x[1], reverse=True)
    results_ltsim.sort(key=lambda x: x[1], reverse=True)
    results_tc.sort(key=lambda x: x[2], reverse=False)

    # HACK: check only head and tail examples
    # results_mean_iou = results_mean_iou[:100] + results_mean_iou[-100:]
    # results_ltsim = results_ltsim[:100] + results_ltsim[-100:]
    # results_tc = results_tc[:100] + results_tc[-100:]

    # save html results
    generate_html_results(
        results=results_mean_iou,
        output_path=output_root / "mean_iou.html",
        title="Layout Visualization: Mean IoU Ranking"
    )

    generate_html_results(
        results=results_ltsim,
        output_path=output_root / "ltsim.html",
        title="Layout Visualization: LTSim Ranking"
    )

    generate_html_results(
        results=results_tc,
        output_path=output_root / "count_stats.html",
        title="Layout Visualization: Count Stats Ranking"
    )


def main():
    args = parse_args()
    visualizer = LayoutVisualizer(scale_factor=args.scale_factor)
    dataset = SciPostGenMMDataset(
        dataset_root=args.dataset_root,
        split=args.split,
        metadata_only=True,
    )
    for topk in args.topks:
        process(args, dataset, visualizer, topk=topk)

if __name__ == "__main__":
    main()
