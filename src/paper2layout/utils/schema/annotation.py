from dataclasses import dataclass
from typing import Optional, Union

import msgspec

from ..utils import BoundingBox, CamelCaseDataClassJsonMixin


class OCRSpan(msgspec.Struct):
    offset: int
    length: int


class OCRWord(msgspec.Struct):
    content: str
    polygon: list[float]  # [x, y] coordinates
    confidence: float
    span: OCRSpan

class OCRPage(msgspec.Struct):
    pageNumber: int
    angle: float
    width: float
    height: float
    unit: str
    words: list[OCRWord]

class OCRDocument(msgspec.Struct):
    content: str
    pages: list[OCRPage]

@dataclass
class Annotation(CamelCaseDataClassJsonMixin):
    id: int
    strid: str
    image_id: int
    image_name: str
    category_id: int
    category_name: str
    bbox: Union[list[float], BoundingBox] # NOTE: # Allow deserialization from a list before converting to BoundingBox
    parents: list[int]
    children: list[int]
    area: float
    # priority: int
    # idcrowd: int
    # segmentation: list[Any]
    # cells: list[Any]
    # azure: Optional[str] = None
    text: Optional[str] = None  # NOTE: contents for "Title", "Author Info", "Section", "Text", and "Caption"

    def __post_init__(self):
        if isinstance(self.bbox, list):
            object.__setattr__(self, 'bbox', BoundingBox(
                left=self.bbox[0],
                top=self.bbox[1],
                width=self.bbox[2],
                height=self.bbox[3],
            ))

@dataclass
class Category(CamelCaseDataClassJsonMixin):
    id: int
    name: str   # "Title", "Author Info", "Section", "Text", "List", "Figure", "Table", "Caption", "Unknown"

@dataclass
class CanvasInfo(CamelCaseDataClassJsonMixin):
    id: int
    file_name: str
    width: float
    height: float

# COCO style
@dataclass
class SciPostGenAnnotation(CamelCaseDataClassJsonMixin):
    categories: list[Category]
    images: list[CanvasInfo]
    annotations: list[Annotation]
