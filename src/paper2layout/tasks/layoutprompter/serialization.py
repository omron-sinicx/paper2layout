from abc import ABC, abstractmethod

from paper2layout.utils.const import LABEL2ID_SCIPOSTGEN_LAYOUT
from paper2layout.utils.schema import HTMLLayout, SciPostGenTextInfo

LAYOUT_GENERATION_PREAMBLE = \
"""
Please generate a layout based on the given information.\n
You need to ensure that the generated layout looks realistic, with elements well aligned and avoiding unnecessary overlap.\n
Layout Domain: scientific poster layout
"""

class BaseSerializer(ABC):
    def __init__(self):
        layout_element_types = list(LABEL2ID_SCIPOSTGEN_LAYOUT.keys())
        self.layout_element_types = ",".join(layout_element_types)

    @abstractmethod
    def build_input(self, layout: HTMLLayout, *, layout_template: HTMLLayout=None, text_info: SciPostGenTextInfo=None) -> str:
        pass

    @staticmethod
    def build_output(layout: HTMLLayout) -> str:
        output_text = "Output: "
        output_text += layout.html
        return output_text

    @staticmethod
    def extract_layout_type(layout: HTMLLayout) -> str:
        types = [block.blockType for block in layout.layoutBlocks]
        indices = [block.layoutStyle.index for block in layout.layoutBlocks]
        type_index_pairs: list[str] = [f"{t} {i}" for t, i in zip(types, indices)]
        return "|".join(type_index_pairs)

    @staticmethod
    def extract_layout_type_size(layout: HTMLLayout) -> str:
        types = [block.blockType for block in layout.layoutBlocks]
        bboxes = [block.layoutStyle.bbox for block in layout.layoutBlocks]
        type_size_pairs: list[str] = [f"{t} {int(bbox.width)} {int(bbox.height)}" for t, bbox in zip(types, bboxes)]
        return "|".join(type_size_pairs)


    @staticmethod
    def build_input_text(text_info: SciPostGenTextInfo, max_text_length: int) -> str:
        paper_texts = text_info.abstract
        if paper_texts == "":
            paper_texts = text_info.introduction
        if paper_texts == "":
            paper_texts = text_info.raw_paper_info
        paper_texts = paper_texts[:max_text_length]
        return paper_texts

    @staticmethod
    def build_input_text_type(text_info: SciPostGenTextInfo, text_layout: HTMLLayout) -> str:
        from collections import Counter
        texts = []

        type_counts = Counter([block.blockType for block in text_layout.layoutBlocks])
        type_counts_str = ", ".join([f"{k}: {v}" for k, v in type_counts.items()])
        texts.append("#Paper element counts")
        texts.append(f"Section: {len(text_info.sectionTitles)}, {type_counts_str}")

        title_length = len(text_info.paperTitle)
        author_length = len(text_info.authorInfo)
        if title_length == 0:
            title_length = 100
        if author_length == 0:
            author_length = 100
        texts.append("#Paper element lengths in characters")
        texts.append(f"Title length: {title_length}")
        texts.append(f"Author length: {author_length}")

        section_lengths = [len(section_text) for section_text in text_info.sectionText]
        for section_title, length in zip(text_info.sectionTitles, section_lengths):
            texts.append(f"{section_title} length: {length}")

        texts.append("#Paper figure/table aspect ratios (width/height)")
        index = 1
        for block in text_layout.layoutBlocks:
            if block.blockType in ["Figure", "Table"]:
                bbox = block.layoutStyle.bbox
                aspect_ratio = bbox.width / (bbox.height + 1e-6)
                texts.append(f"{block.blockType} {index}: {aspect_ratio:.2f}")
                index += 1

        return "\n".join(texts)

class UnconditionalSerializer(BaseSerializer):
    def __init__(self):
        super().__init__()
        self.task_type = (
            "Task: Unconditional layout generation.\n"
            f"Please use layout element types: {self.layout_element_types}."
        )

    def build_input(self, layout: HTMLLayout) -> str:
        input_text = "Input:\n"
        input_text += layout.html_canvas
        return input_text


class TextType2LayoutSerializer(BaseSerializer):
    def __init__(self):
        super().__init__()
        self.task_type = (
            f"Task: Layout generation conditioned on paper statistics.\n"
            f"Please use layout element types: {self.layout_element_types}."
        )

    def build_input(self, layout: HTMLLayout, text_info: SciPostGenTextInfo, text_layout: HTMLLayout) -> str:
        input_text = "Paper Info: "
        input_text += self.build_input_text_type(text_info, text_layout)
        input_text += "\n"
        input_text += "Input: "
        input_text += layout.html_canvas
        return input_text

class CompletionSerializer(BaseSerializer):
    def __init__(self):
        super().__init__()
        self.task_type = (
            "Task: Layout completion conditioned on partial layout.\n"
            f"Please use layout element types: {self.layout_element_types}."
        )

    def build_input(self, layout: HTMLLayout) -> str:
        input_text = "Input: "
        input_text += layout.html_completion
        return input_text

class CompletionTextTypeSerializer(BaseSerializer):
    def __init__(self):
        super().__init__()
        self.task_type = (
            "Task: Layout completion conditioned on partial layout and paper statistics.\n"
            f"Please use layout element types: {self.layout_element_types}."
        )

    def build_input(self, layout: HTMLLayout, text_info: SciPostGenTextInfo, text_layout: HTMLLayout) -> str:
        input_text = "Paper Info: "
        input_text += self.build_input_text_type(text_info, text_layout)
        input_text += "\n"
        input_text += "Input: "
        input_text += layout.html_completion
        return input_text
