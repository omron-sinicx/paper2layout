import seaborn as sns
from PIL import Image, ImageDraw

from paper2layout.utils.const import ID2LABEL_SCIPOSTGEN_LAYOUT


class LayoutVisualizer:
    def __init__(self, scale_factor: float):
        self.scale_factor = scale_factor
        self._label2color = None

    def draw_layout(self, labels: list, bboxes: list, canvas_width: int, canvas_height: int) -> Image:
        img = Image.new("RGB", (canvas_width, canvas_height), color=(255, 255, 255))
        draw = ImageDraw.Draw(img, "RGBA")
        areas = [bbox[2] * bbox[3] for bbox in bboxes]
        indices = sorted(range(len(areas)), key=lambda i: areas[i], reverse=True)

        for i in indices:
            bbox, label = bboxes[i], labels[i]
            color = self.label2color[label]
            alpha = 100
            c_fill = color + (alpha,)
            x1, y1, x2, y2 = bbox
            x2 += x1
            y2 += y1
            if x2 <= x1 or y2 <= y1:
                continue
            draw.rectangle([x1, y1, x2, y2], outline=color, fill=c_fill)
        return img

    @property
    def label2color(self):
        if self._label2color is None:
            n_classes = len(ID2LABEL_SCIPOSTGEN_LAYOUT)
            palette = sns.color_palette("husl", n_colors=n_classes)
            rgb_colors = [tuple(int(c * 255) for c in color) for color in palette]
            self._label2color = {label_id: rgb_colors[i] for i, label_id in enumerate(sorted(ID2LABEL_SCIPOSTGEN_LAYOUT.keys()))}
        return self._label2color

    def __call__(self, labels: list[int], bboxes: list[tuple[int, int, int, int]], canvas_width: int, canvas_height: int) -> Image:
        bboxes = [(x * self.scale_factor, y * self.scale_factor, w * self.scale_factor, h * self.scale_factor) for (x, y, w, h) in bboxes]
        canvas_width = int(canvas_width * self.scale_factor)
        canvas_height = int(canvas_height * self.scale_factor)
        return self.draw_layout(labels, bboxes, canvas_width, canvas_height)
