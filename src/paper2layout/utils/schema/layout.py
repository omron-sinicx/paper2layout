from dataclasses import dataclass

import numpy as np

from ..utils import BoundingBox, CamelCaseDataClassJsonMixin


@dataclass
class LayoutStyle(CamelCaseDataClassJsonMixin):
    index: int
    bbox: BoundingBox

    @property
    def html(self) -> str:
        # NOTE: e.g.) index: 6; left: 10px; top: 143px; width: 100px; height: 13px
        return f"left: {int(self.bbox.left)}px; top: {int(self.bbox.top)}px; width: {int(self.bbox.width)}px; height: {int(self.bbox.height)}px;"

    @property
    def bbox_px(self) -> tuple[int, int, int, int]:
        # NOTE: e.g.) (10, 143, 100, 13)
        return (
            int(self.bbox.left),
            int(self.bbox.top),
            int(self.bbox.width),
            int(self.bbox.height),
        )

@dataclass
class LayoutBlock(CamelCaseDataClassJsonMixin):
    typeId: int
    blockType: str
    layoutStyle: LayoutStyle
    contents: str = ""
    columnId: int = -1

    @property
    def html(self) -> str:
        # NOTE: <div class="block_name" style=LayoutStyle>[contents]</div>
        return f"<div class='{self.blockType}' style='{self.layoutStyle.html}'>{self.contents}</div>"

@dataclass
class HTMLLayout(CamelCaseDataClassJsonMixin):
    layoutBlocks: list[LayoutBlock]
    canvasWidth: int
    canvasHeight: int

    @property
    def html_prefix(self) -> str:
        # NOTE: <html><body>
        return "<html><body>"

    @property
    def html_suffix(self) -> str:
        # NOTE: </body></html>
        return "</body></html>"

    @property
    def html_canvas(self) -> str:
        canvas_str = f"<div class='canvas' style='left: 0px; top: 0px; width: {self.canvasWidth}px; height: {self.canvasHeight}px'></div>"
        return f"{self.html_prefix}{canvas_str}{self.html_suffix}"

    @property
    def html(self) -> str:
        # NOTE: <html><body>[LayoutBlock1] [LayoutBlock2] ...</body></html>
        canvas_str = self.html_canvas
        blocks_str = "".join([block.html for block in self.layoutBlocks])
        return f"{self.html_prefix}{canvas_str}{blocks_str}{self.html_suffix}"

    @property
    def html_completion(self) -> str:
        canvas_str = self.html_canvas

        bboxes = [block.layoutStyle.bbox_px for block in self.layoutBlocks]
        areas = np.array([w * h for (_, _, w, h) in bboxes])
        sorted_areas = np.argsort(-areas)
        drop_indices = sorted_areas[2:]

        blocks_str = "".join([block.html for idx, block in enumerate(self.layoutBlocks) if idx not in drop_indices])
        return f"{self.html_prefix}{canvas_str}{blocks_str}{self.html_suffix}"
