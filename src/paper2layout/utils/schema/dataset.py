from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

from .layout import HTMLLayout


# NOTE: store section-level information in paper and poster
@dataclass(frozen=True)
class SciPostGenTextInfo:
    paperTitle: str
    authorInfo: str
    sectionTitles: list[str]
    sectionText: list[str]

    @property
    def abstract(self) -> str:
        for idx, section_title in enumerate(self.sectionTitles):
            if "abstract" in section_title.lower():
                return self.sectionText[idx]
        return ""

    @property
    def introduction(self) -> str:
        for idx, section_title in enumerate(self.sectionTitles):
            if "introduction" in section_title.lower():
                return self.sectionText[idx]
        return ""

    @property
    def raw_paper_info(self) -> str:
        ret = f"Title: {self.paperTitle}\n"
        ret += f"Authors: {self.authorInfo}\n"
        for idx, (section_title, text) in enumerate(zip(self.sectionTitles, self.sectionText)):
            ret += f"Section {idx}: {section_title}\n"
            ret += f"Text {idx}: {text}\n"
        return ret

    @property
    def sections(self) -> list[str]:
        ret = []
        for idx, section_title in enumerate(self.sectionTitles):
            ret.append(f"{section_title}: {self.sectionText[idx]}")
        return ret

    @property
    def main_texts(self) -> str:
        ret = ""
        for idx, text in enumerate(self.sectionText):
            ret += f"Text {idx}: {text}\n"
        return ret

@dataclass(frozen=True)
class SciPostGenImageInfo:
    image_id: int
    image: Union[str, Path] # can be a caption, base64, or BatchFeature from transformers

@dataclass(frozen=True)
class SciPostGenPaper:
    layout: HTMLLayout
    textInfo: SciPostGenTextInfo    # parse from mmd file
    documents: Optional[list[SciPostGenImageInfo]] = None   # paper pages
    figures: Optional[list[SciPostGenImageInfo]] = None     # figures
    tables: Optional[list[SciPostGenImageInfo]] = None      # tables

@dataclass(frozen=True)
class SciPostGenPoster:
    layout: HTMLLayout
    layout_silver: Optional[HTMLLayout] = None
    poster_canvas: Optional[SciPostGenImageInfo] = None   # single poster canvas
    layout_canvas: Optional[SciPostGenImageInfo] = None   # single poster layout
    figures: Optional[list[SciPostGenImageInfo]] = None   # poster figures
    tables: Optional[list[SciPostGenImageInfo]] = None    # poster tables

@dataclass(frozen=True)
class SciPostGen:
    example_id: str
    paper: SciPostGenPaper
    poster: SciPostGenPoster
