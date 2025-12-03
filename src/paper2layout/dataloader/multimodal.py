from typing import Optional

import torch
from torch.utils.data import Sampler
from transformers.image_processing_utils import BatchFeature

from paper2layout.dataloader.base import BaseDataLoader
from paper2layout.datasets import ScipostGenBaseDataset


class SciPostGenMMDataLoader(BaseDataLoader):
    def __init__(self, dataset: ScipostGenBaseDataset, batch_size: int, shuffle: bool = False, num_workers: int = 4, sampler: Optional[Sampler] = None):
        super().__init__(dataset=dataset, batch_size=batch_size, collate_fn=self.collate_fn, shuffle=shuffle, num_workers=num_workers, sampler=sampler)
        self.chunk_size = dataset.num_chunks
        self.metadata_only = dataset.metadata_only
        if not self.metadata_only:
            self.channels = len(dataset.image_processor.image_mean)
            self.image_width = int(dataset.image_processor.size["width"])
            self.image_height = int(dataset.image_processor.size["height"])
            self.pad_image = torch.empty(self.channels, self.image_height, self.image_width)

    def _extract_pixel_values(self, batch_feature_list: list[BatchFeature], do_pad: bool=True) -> torch.Tensor:
        tensor_list = [f["pixel_values"].squeeze(0) for f in batch_feature_list]  # (1, C, H, Q) -> (C, H, W)

        if len(tensor_list) > 0:
            assert tensor_list[0].shape == (self.channels, self.image_height, self.image_width), f"Expected image shape {(self.channels, self.image_height, self.image_width)}, got {tensor_list[0].shape}"

        if do_pad:
            while len(tensor_list) < self.chunk_size:
                # Pad with zeros if the batch size is less than chunk size
                tensor_list.append(torch.zeros_like(self.pad_image, dtype=torch.float32))
            return torch.stack(tensor_list, dim=0)  # (chunks, C, H, W)
        else:
            return tensor_list[0].clone().detach()  # (C, H, W)

    def collate_fn(self, batch: list[dict]) -> dict:
        if self.metadata_only:
            # If metadata_only is True, we only return example_ids and metadata
            return {
                "example_ids": [item["example_id"] for item in batch],
                "metadata": [item["metadata"] for item in batch],
            }

        input_ids_list = []
        attention_mask_list = []
        bbox_list = []

        paper_document_images = []
        paper_figure_images = []
        paper_table_images = []
        poster_canvas_images = []
        poster_canvas_layout_images = []

        layout_categories = []
        layout_bboxes = []
        layout_attention_mask_list = []

        paper_categories = []
        paper_bboxes = []
        paper_attention_mask_list = []

        for example in batch:
            # Text
            text_features = example["text"]
            input_ids_list.append(text_features["input_ids"])
            attention_mask_list.append(text_features["attention_mask"])
            if text_features["bbox"] is not None:
                bbox_list.append(text_features["bbox"])

            # Image
            image_features = example["image"]
            paper_document_images.append(self._extract_pixel_values(image_features["paper_documents"]))

            # Paper figures and tables
            paper_figure_images.append(self._extract_pixel_values(image_features["paper_figures"]))
            paper_table_images.append(self._extract_pixel_values(image_features["paper_tables"]))

            # Poster canvas is not chunked, so we don't pad it
            poster_canvas_images.append(self._extract_pixel_values(image_features["poster_canvas"], do_pad=False))
            poster_canvas_layout_images.append(self._extract_pixel_values(image_features["poster_layout"], do_pad=False))

            # Layout
            layout_categories.append(example["layout"]["category_type_ids"])
            layout_bboxes.append(example["layout"]["bboxes"])
            layout_attention_mask_list.append(example["layout"]["attention_mask"])

            # Paper layout
            paper_categories.append(example["paper"]["category_type_ids"])
            paper_bboxes.append(example["paper"]["bboxes"])
            paper_attention_mask_list.append(example["paper"]["attention_mask"])
        return {
            "example_ids": [item["example_id"] for item in batch],
            "text":{
                "input_ids": torch.cat(input_ids_list, dim=0),           # (B * chunks, seq_len)
                "attention_mask": torch.cat(attention_mask_list, dim=0), # (B * chunks, seq_len)
                "bbox": torch.cat(bbox_list, dim=0) if len(bbox_list) > 0 else None,  # (B * chunks, seq_len, 4)
            },
            "image":{
                "paper_documents": torch.cat(paper_document_images, dim=0),  # (B * chunks, C, H, W)
                "paper_figures": torch.cat(paper_figure_images, dim=0),  # (B * chunks, C, H, W)
                "paper_tables": torch.cat(paper_table_images, dim=0),    # (B * chunks, C, H, W)
                "poster_canvas": torch.stack(poster_canvas_images, dim=0),  # (B, C, H, W)
                "poster_layout": torch.stack(poster_canvas_layout_images, dim=0),  # (B, C, H, W)
            },
            "layout": {
                "category_type_ids": torch.stack(layout_categories, dim=0),  # (B, num_layouts)
                "bboxes": torch.stack(layout_bboxes, dim=0),  # (B, num_layouts, 4)
                "attention_mask": torch.stack(layout_attention_mask_list, dim=0),  # (B, num_layouts)
            },
            "paper": {
                "category_type_ids": torch.stack(paper_categories, dim=0),  # (B, num_paper_blocks)
                "bboxes": torch.stack(paper_bboxes, dim=0),  # (B, num_paper_blocks, 4)
                "attention_mask": torch.stack(paper_attention_mask_list, dim=0),  # (B, num_paper_blocks)
            },
        }
