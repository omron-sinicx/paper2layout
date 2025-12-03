from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class PaperPath:
    paper_dir: Path
    paper_image_dir: Path
    text_ocr_dir: Path
    mmd_dir: Path
    figure_dir: Path
    table_dir: Path
    annotation_file: Path   # NOTE: coco style bbox annotation

@dataclass(frozen=True)
class PosterPath:
    poster_dir: Path
    poster_image_dir: Path
    text_ocr_dir: Path
    figure_dir: Path
    table_dir: Path
    annotation_file: Path   # NOTE: coco style bbox annotation

    # Optional fields for layout generation
    annotation_file_silver: Path
    layout_image_dir: Optional[Path] = None

@dataclass(frozen=True)
class SciPostGenPath:
    id_file: Path
    paper: PaperPath
    poster: PosterPath
