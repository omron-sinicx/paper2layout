import bs4

from paper2layout.utils.const import LABEL2ID_SCIPOSTGEN_LAYOUT
from paper2layout.utils.schema import (
    BoundingBox,
    HTMLLayout,
    LayoutBlock,
    LayoutStyle,
)


def _strip_px(val: str) -> float:
    # Remove 'px'
    val = val.strip()
    return float(val[:-2]) if val.endswith("px") else float(val)

def _parse_style(index: int, style_string: str) -> LayoutStyle:
    """
    Parse a style string and return a LayoutStyle object.

    style_string: str, e.g. 'index: 6; left: 10px; top: 143px; width: 100px; height: 13px'
    Returns a LayoutStyle object with the parsed values.
    """
    # style_dict = dict(re.findall(r'(\w+):\s*([^;]+)', style_string))
    style_dict = {}
    for item in style_string.split(";"):
        if ":" in item:
            key, value = item.split(":")
            style_dict[key.strip()] = value.strip()

    return LayoutStyle(
        index=index,
        bbox=BoundingBox(
            left=float(_strip_px(style_dict["left"])),
            top=float(_strip_px(style_dict["top"])),
            width=float(_strip_px(style_dict["width"])),
            height=float(_strip_px(style_dict["height"])),
        ),
    )

def string_to_html_layout(html_string: str) -> HTMLLayout:
    """
    Convert HTML string to HTMLLayout object.

    html_string: str, e.g. '<div class="block_name" style="index: 6; left: 10px; top: 143px; width: 100px; height: 13px">[contents]</div>'
    Returns an HTMLLayout object with the parsed layout blocks.
    """
    soup = bs4.BeautifulSoup(html_string, "html.parser")
    layout_blocks = []

    # Find the canvas div and extract its style
    canvas_div = soup.find("div", class_="canvas")
    canvas_style = _parse_style(index=999, style_string=canvas_div.get("style", ""))
    canvas_width = canvas_style.bbox.width
    canvas_height = canvas_style.bbox.height

    for idx, div in enumerate(soup.find_all("div")):
        block_type = div.get("class")
        # Skip empty or canvas blocks
        if not block_type or len(block_type) == 0 or block_type[0] == "canvas":
            continue
        block_type = block_type[0]

        style = div.get("style", "")
        contents = div.get_text()

        # Extract style properties
        layout_style: LayoutStyle = _parse_style(index=idx, style_string=style)

        layout_block = LayoutBlock(
            typeId=LABEL2ID_SCIPOSTGEN_LAYOUT[block_type],
            blockType=block_type,
            layoutStyle=layout_style,
            contents=contents,
        )
        layout_blocks.append(layout_block)

    html_layout = HTMLLayout(
        layoutBlocks=layout_blocks,
        canvasWidth=int(canvas_width),
        canvasHeight=int(canvas_height),
    )
    return html_layout
