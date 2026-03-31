import argparse
from pathlib import Path

from paper2layout.utils.const import ID2LABEL_SCIPOSTGEN_LAYOUT
from paper2layout.utils.schema import HTMLLayout


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert demo layout JSON files to PPTX.")
    parser.add_argument("--json-root", type=Path, default="./demo/poster_output/json", help="Path to demo JSON root directory")
    parser.add_argument("--output-root", type=Path, default="./demo/poster_output/pptx", help="Path to output PPTX directory")
    parser.add_argument("--topks", type=int, nargs="+", default=list(range(1, 11)), help="Top-k directories to convert")
    parser.add_argument("--canvas-dpi", type=float, default=300.0, help="Canvas pixel to inch conversion (px / dpi)")
    parser.add_argument(
        "--color-style",
        type=str,
        default="pastel",
        choices=["pastel", "outline", "solid"],
        help="Color style: pastel (light fill), outline (no fill), solid (strong fill)",
    )
    return parser.parse_args()


def _type_color(type_id: int) -> tuple[int, int, int]:
    palette = {
        0: (31, 119, 180),
        1: (255, 127, 14),
        2: (44, 160, 44),
        3: (214, 39, 40),
        4: (148, 103, 189),
        5: (140, 86, 75),
    }
    return palette.get(type_id, (127, 127, 127))


def _to_emu(v: float) -> int:
    return max(1, int(round(v)))


def _lighten_color(rgb: tuple[int, int, int], ratio: float = 0.70) -> tuple[int, int, int]:
    # ratio=0.70 means 70% toward white (very light/pastel)
    r, g, b = rgb
    rr = int(round(r + (255 - r) * ratio))
    gg = int(round(g + (255 - g) * ratio))
    bb = int(round(b + (255 - b) * ratio))
    return rr, gg, bb


def render_layout_to_pptx(layout: HTMLLayout, output_path: Path, canvas_dpi: float, color_style: str) -> None:
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.enum.shapes import MSO_SHAPE
        from pptx.util import Emu, Inches, Pt
    except Exception as e:
        raise RuntimeError("python-pptx is required. Please run: uv add python-pptx") from e

    canvas_w = float(layout.canvasWidth)
    canvas_h = float(layout.canvasHeight)
    if canvas_w <= 0 or canvas_h <= 0:
        raise ValueError(f"Invalid layout canvas size: ({layout.canvasWidth}, {layout.canvasHeight})")
    if canvas_dpi <= 0:
        raise ValueError(f"canvas-dpi must be > 0, got {canvas_dpi}")

    prs = Presentation()
    prs.slide_width = Inches(canvas_w / canvas_dpi)
    prs.slide_height = Inches(canvas_h / canvas_dpi)

    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)

    slide_w = float(prs.slide_width)
    slide_h = float(prs.slide_height)

    scale_x = slide_w / canvas_w
    scale_y = slide_h / canvas_h

    for block in layout.layoutBlocks:
        x, y, w, h = block.layoutStyle.bbox_px
        if w <= 0 or h <= 0:
            continue

        left = _to_emu(x * scale_x)
        top = _to_emu(y * scale_y)
        width = _to_emu(w * scale_x)
        height = _to_emu(h * scale_y)

        shape = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Emu(left),
            Emu(top),
            Emu(width),
            Emu(height),
        )

        base_r, base_g, base_b = _type_color(int(block.typeId))
        shape.line.color.rgb = RGBColor(base_r, base_g, base_b)

        if color_style == "outline":
            shape.fill.background()
        elif color_style == "pastel":
            light_r, light_g, light_b = _lighten_color((base_r, base_g, base_b), ratio=0.70)
            shape.fill.solid()
            shape.fill.fore_color.rgb = RGBColor(light_r, light_g, light_b)
            shape.fill.transparency = 0.0
        else:  # solid
            shape.fill.solid()
            shape.fill.fore_color.rgb = RGBColor(base_r, base_g, base_b)
            shape.fill.transparency = 0.35

        label = block.blockType or ID2LABEL_SCIPOSTGEN_LAYOUT.get(int(block.typeId), str(block.typeId))
        text_frame = shape.text_frame
        text_frame.clear()
        paragraph = text_frame.paragraphs[0]
        paragraph.text = label
        paragraph.font.size = Pt(10)
        paragraph.font.bold = True
        paragraph.font.color.rgb = RGBColor(0, 0, 0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(output_path)


def process_topk(args: argparse.Namespace, topk: int) -> int:
    topk_dir = args.json_root / f"top-{topk}"
    if not topk_dir.exists():
        print(f"[skip] {topk_dir} does not exist")
        return 0

    json_paths = sorted(topk_dir.glob("*.json"))
    if not json_paths:
        print(f"[skip] no json files under {topk_dir}")
        return 0

    out_dir = args.output_root / f"top-{topk}"
    out_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    for json_path in json_paths:
        layout = HTMLLayout.from_json(json_path.read_text(encoding="utf-8"))
        pptx_path = out_dir / f"{json_path.stem}.pptx"
        render_layout_to_pptx(
            layout=layout,
            output_path=pptx_path,
            canvas_dpi=args.canvas_dpi,
            color_style=args.color_style,
        )
        converted += 1

    print(f"[ok] top-{topk}: converted {converted} files -> {out_dir}")
    return converted


def main() -> None:
    args = parse_args()
    args.json_root = Path(args.json_root)
    args.output_root = Path(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=True)

    total = 0
    for topk in args.topks:
        total += process_topk(args, topk)

    print(f"done: converted {total} json files to pptx")


if __name__ == "__main__":
    main()
