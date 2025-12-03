import random

import numpy as np

from paper2layout.utils.schema import (
    HTMLLayout,
    SciPostGenTextInfo,
)

random.seed(42)

def convert_poster_to_stats_vector(
    canvas_width: float,
    canvas_height: float,
    layout: HTMLLayout,
    label_types: list[str] = ["Section", "Text", "Figure", "Table", "Caption"],
    include_bbox_stats: bool = True
) -> np.ndarray:
    """Convert HTMLLayout to a statistical embedding. If include_bbox_stats=False, only label-level stats are included."""
    normed_bboxes_per_type = {label: [] for label in label_types}
    for block in layout.layoutBlocks:
        bbox = block.layoutStyle.bbox
        _normed_bbox = bbox.normalized_bbox(width=canvas_width, height=canvas_height)
        if block.blockType in normed_bboxes_per_type.keys():
            normed_bboxes_per_type[block.blockType].append(_normed_bbox)

    all_stats = []
    for label in label_types:
        all_stats.append(len(normed_bboxes_per_type[label]))  # count of each type

        if not include_bbox_stats:
            continue

        _normed_bbox = np.array(normed_bboxes_per_type[label], dtype=np.float32)
        if len(_normed_bbox) == 0:
            all_stats.extend([0.0])
            continue

        width, height = _normed_bbox[:, 2], _normed_bbox[:, 3]
        area = width * height
        all_stats.extend([np.sum(area)])

    stats_vector = np.array(all_stats, dtype=np.float32)
    return stats_vector  # (D,)

def convert_paper_to_stats_vector(
    text_info: SciPostGenTextInfo,
    layout: HTMLLayout,
    include_bbox_stats: bool = True,
):
    # text stats
    section_lengths = [len(t) for t in text_info.sectionText]
    total_char_count = sum(len(t) for t in text_info.sectionText)
    char_per_section = [len(t.split()) for t in text_info.sectionText]

    # number of sections, total char count, mean chars per section, std chars per section, max chars per section
    text_stats = [len(section_lengths), total_char_count, np.mean(char_per_section), np.std(char_per_section), max(char_per_section)]

    label_types = ["Figure", "Table"]
    layout_stats = convert_poster_to_stats_vector(
        canvas_width=layout.canvasWidth,
        canvas_height=layout.canvasHeight,
        layout=layout,
        label_types=label_types,
        include_bbox_stats=include_bbox_stats,
    )

    stats_vector = np.concatenate([np.array(text_stats, dtype=np.float32), layout_stats])
    return stats_vector  # (D,)
