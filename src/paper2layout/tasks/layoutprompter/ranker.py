from typing import Optional

import torch

from paper2layout.datasets import SciPostGenMMDataset
from paper2layout.metrics.layout import eval_alignment, eval_maximum_iou, eval_overlap
from paper2layout.utils.schema.layout import HTMLLayout
from paper2layout.utils.utils import convert_xywh_to_ltrb

LAMBDA_1 = 0.2
LAMBDA_2 = 0.2
LAMBDA_3 = 0.6

class LayoutRanker:

    def __init__(self, val_dataset: Optional[SciPostGenMMDataset] = None):
        self.val_dataset = val_dataset
        if val_dataset:
            self.val_layouts = []
            for data in val_dataset:
                example = data["metadata"]
                layout = example.poster.layout
                canvas_width = int(layout.canvasWidth)
                canvas_height = int(layout.canvasHeight)
                normed_bbox_xywh = [
                    block.layoutStyle.bbox.normalized_bbox(width=canvas_width, height=canvas_height)
                    for block in layout.layoutBlocks
                ]
                self.val_layouts.append({
                    "category": [block.typeId for block in layout.layoutBlocks],
                    "bbox": [convert_xywh_to_ltrb(bbox) for bbox in normed_bbox_xywh]
                })

    def __call__(self, predicted_layouts: list[HTMLLayout]):
        metrics = []
        for pred_layout in predicted_layouts:
            canvas_width = int(pred_layout.canvasWidth)
            canvas_height = int(pred_layout.canvasHeight)
            normed_bboxes_xywh = [
                block.layoutStyle.bbox.normalized_bbox(width=canvas_width, height=canvas_height)
                for block in pred_layout.layoutBlocks
            ]
            pred_bboxes = [convert_xywh_to_ltrb(normed_bbox_xywh) for normed_bbox_xywh in normed_bboxes_xywh]
            pred_labels = [block.typeId for block in pred_layout.layoutBlocks]

            # Compute metrics
            assert len(pred_bboxes) == len(pred_labels)
            overlap = eval_overlap(bboxes=[pred_bboxes])
            alignment = eval_alignment(bboxes=[pred_bboxes])
            if self.val_dataset:
                pred_layouts = {
                    "category": pred_labels,
                    "bbox": pred_bboxes,
                }
                max_iou, _ = eval_maximum_iou(
                    layout_1=pred_layouts,
                    reference_layouts=self.val_layouts
                )
                metrics.append([overlap, alignment, max_iou])
            else:
                metrics.append([overlap, alignment])
        metrics = torch.tensor(metrics)
        min_vals, _ = torch.min(metrics, 0, keepdim=True)
        max_vals, _ = torch.max(metrics, 0, keepdim=True)
        scaled_metrics = (metrics - min_vals) / (max_vals - min_vals)
        if self.val_dataset:
            quality = (
                scaled_metrics[:, 0] * LAMBDA_1           # Overlap
                + scaled_metrics[:, 1] * LAMBDA_2         # Alignment
                + (1 - scaled_metrics[:, 2]) * LAMBDA_3   # Max. IoU
            )
        else:
            quality = (
                scaled_metrics[:, 0] * LAMBDA_1     # Overlap
                + scaled_metrics[:, 1] * LAMBDA_2   # Alignment
            )
        pred_layouts_with_score = sorted(zip(predicted_layouts, quality), key=lambda x: x[1])
        ranked_predictions = [item[0] for item in pred_layouts_with_score]
        return ranked_predictions
