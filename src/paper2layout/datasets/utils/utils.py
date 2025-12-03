import re
from pathlib import Path

from paper2layout.utils.const import LABEL2ID_SCIPOSTGEN_LAYOUT
from paper2layout.utils.schema import (
    Annotation,
    BoundingBox,
    HTMLLayout,
    LayoutBlock,
    LayoutStyle,
    OCRDocument,
    SciPostGenImageInfo,
    SciPostGenTextInfo,
)


def load_image_paths(example_id: str, mapper: dict[str, list[Path]], max_image_chunks: int = 8) -> list[SciPostGenImageInfo]:
    image_paths = [
        p for p in mapper.get(example_id, []) if p.suffix.lower() in [".png", ".jpg"]
    ]
    image_paths = sorted(image_paths)  # sort by file name to ensure consistent order
    image_paths = image_paths[:max_image_chunks]
    return [
        SciPostGenImageInfo(
            image_id=f"{example_id}_{i}",
            image=image_path
        )
        for i, image_path in enumerate(image_paths)
    ]

def parse_mmd(mmd_text: str) -> SciPostGenTextInfo:
    """Parse the text to SciPostGenTextInfo"""
    # normalize line endings
    mmd_text = mmd_text.replace("\r\n", "\n").replace("\r", "\n")

    # Match the first H1-level title as paper title (single `#`)
    title_match = re.search(r"^# (.+)", mmd_text, re.MULTILINE)
    paper_title = title_match.group(1).strip() if title_match else ""

    # find start of first section (`##` or more)
    section_start_match = re.search(r"^#{2,} .+", mmd_text, re.MULTILINE)
    first_section_start = section_start_match.start() if section_start_match else len(mmd_text)

    # extract author info: from end of title line to start of first section
    author_info_start = title_match.end() if title_match else 0
    author_info = mmd_text[author_info_start:first_section_start].strip()

    # extract Abstract block (starting with optional ###### Abstract or ## Abstract)
    abstract_match = re.search(r"^#{2,6} *Abstract *\n(.*?)(?=^#{2,} |\Z)", mmd_text, re.DOTALL | re.MULTILINE)
    abstract_text = abstract_match.group(1).strip() if abstract_match else None

    # extract section titles and text (including subsection title, and main text) using only level-2 headings and below
    section_pattern = re.compile(r"^## (.+?)\n(.*?)(?=^## |\Z)", re.DOTALL | re.MULTILINE)
    sections = section_pattern.findall(mmd_text)

    if abstract_text:
        sections.insert(0, ("Abstract", abstract_text))

    remove_idx = -1
    for idx, (title, _) in enumerate(sections):
        if "Reference" in title or "Acknowledgement" in title:
            remove_idx = idx
            break
    section_titles = [title.strip() for title, _ in sections[:remove_idx]] if remove_idx != -1 else [title.strip() for title, _ in sections]
    section_texts = [text.strip() for _, text in sections[:remove_idx]] if remove_idx != -1 else [text.strip() for _, text in sections]

    return SciPostGenTextInfo(
        paperTitle=paper_title,
        authorInfo=author_info,
        sectionTitles=section_titles,
        sectionText=section_texts,
    )

def annotation_to_paper_layout(annotations: list[Annotation], canvas_width: int, canvas_height: int) -> HTMLLayout:
    # NOTE: Annotations include only figure, table, caption blocks in main text.
    layout_blocks = []
    for idx, annotation in enumerate(annotations):
        category_name = annotation.category_name
        assert category_name in LABEL2ID_SCIPOSTGEN_LAYOUT, f"Unknown category name: {category_name}"

        layout_style = LayoutStyle(
            index=idx,
            bbox=BoundingBox(
                left=annotation.bbox.left,
                top=annotation.bbox.top,
                width=annotation.bbox.width,
                height=annotation.bbox.height
            ),
        )
        layout_blocks.append(
            LayoutBlock(
                blockType=category_name,
                typeId=LABEL2ID_SCIPOSTGEN_LAYOUT[category_name],
                layoutStyle=layout_style,
                contents=annotation.text if annotation.text else ""
            )
        )
    return HTMLLayout(
        layoutBlocks=layout_blocks,
        canvasWidth=canvas_width,
        canvasHeight=canvas_height
    )

def annotation_to_poster_layout(annotations: list[Annotation], canvas_width: int, canvas_height: int, ocr_documents: OCRDocument) -> HTMLLayout:
    layout_blocks = []
    for idx, annotation in enumerate(annotations):

        category_name = annotation.category_name

        # NOTE: disable this block when calculating poster stats
        if category_name == "List" or category_name == "Author Info":
            # HACK: "List" or "Author Info" -> "Text"
            category_name = "Text"

        # HACK: Skip "Unknown"
        if category_name == "Unknown":
            print(f"Skipping annotation {annotation.id} with category {category_name}")
            continue
        assert category_name in LABEL2ID_SCIPOSTGEN_LAYOUT, f"Unknown category name: {category_name}"

        layout_style = LayoutStyle(
            index=idx,
            bbox=BoundingBox(
                left=annotation.bbox.left,
                top=annotation.bbox.top,
                width=annotation.bbox.width,
                height=annotation.bbox.height
            ),
        )
        layout_blocks.append(
            LayoutBlock(
                blockType=category_name,
                typeId=LABEL2ID_SCIPOSTGEN_LAYOUT[category_name],
                layoutStyle=layout_style,
                contents=""
            )
        )

    # # NOTE: disable when training and evaluating on SciPostGen
    # ocr_words = ocr_documents.pages[0].words
    # poly_list = [word.polygon for word in ocr_words]
    # if len(poly_list) == 0:
    #     return HTMLLayout(
    #         layoutBlocks=layout_blocks,
    #         canvasWidth=canvas_width,
    #         canvasHeight=canvas_height
    #     )

    # # Add OCR words as contents
    # polys = np.array(poly_list, dtype=np.float32)
    # xs = polys[:, ::2]
    # ys = polys[:, 1::2]
    # min_xs, min_ys = np.min(xs, axis=1), np.min(ys, axis=1)
    # max_xs, max_ys = np.max(xs, axis=1), np.max(ys, axis=1)
    # cent_xs, cent_ys = (min_xs + max_xs) / 2, (min_ys + max_ys) / 2

    # for idx, ocr_word in enumerate(ocr_words):
    #     cx, cy = cent_xs[idx], cent_ys[idx]
    #     for block in layout_blocks:
    #         bbox = block.layoutStyle.bbox
    #         # Check if the OCR word's bounding box is within the layout block's bounding box
    #         if (bbox.left <= cx <= bbox.left + bbox.width and
    #             bbox.top <= cy <= bbox.top + bbox.height):
    #             block.contents += f"{ocr_word.content} "
    #             break

    # Create a LayoutBlock for the annotation
    return HTMLLayout(
        layoutBlocks=layout_blocks,
        canvasWidth=canvas_width,
        canvasHeight=canvas_height
    )
