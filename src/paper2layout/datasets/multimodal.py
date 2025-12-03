from pathlib import Path
from typing import Union

import torch
from PIL import Image
from transformers import (
    AutoTokenizer,
    DebertaV2Tokenizer,
    DeiTImageProcessor,
    LayoutLMv3ImageProcessor,
    LayoutLMv3Tokenizer,
)
from transformers.image_processing_utils import BatchFeature
from transformers.utils import PaddingStrategy

from paper2layout.datasets import ScipostGenBaseDataset
from paper2layout.datasets.utils.utils import (
    annotation_to_paper_layout,
    annotation_to_poster_layout,
    load_image_paths,
    parse_mmd,
)
from paper2layout.utils.const import MAX_BBOX_SIZE
from paper2layout.utils.schema import (
    HTMLLayout,
    OCRDocument,
    SciPostGen,
    SciPostGenImageInfo,
    SciPostGenPaper,
    SciPostGenPoster,
)
from paper2layout.utils.utils import convert_xywh_to_ltrb


class SciPostGenMMDataset(ScipostGenBaseDataset):

    def __init__(self,
                dataset_root: Union[str, Path],     # NOTE: path/to/scipostgen
                split: str,
                num_chunks: int = 8,
                tokenizer: str = "",
                image_processor: str = "",
                pool_size: int = -1,
                metadata_only: bool = False,  # whether to use retrieval mode
                ):
        super().__init__(dataset_root=dataset_root, split=split, num_chunks=num_chunks, pool_size=pool_size)
        self.metadata_only = metadata_only
        if metadata_only:
            self.text_tokenizer = None
            self.image_processor = None
        else:
            self.text_tokenizer = AutoTokenizer.from_pretrained(tokenizer, use_fast=False)
            self.max_seq_length = min(self.text_tokenizer.model_max_length, 512)
            if "layoutlmv3" in image_processor:
                self.image_processor = LayoutLMv3ImageProcessor.from_pretrained(image_processor, apply_ocr=False)
            elif "dit" in image_processor:
                self.image_processor = DeiTImageProcessor.from_pretrained(image_processor)
            else:
                raise ValueError(f"Unsupported image processor: {image_processor}")

    def _load_paper(self, example_id: str) -> SciPostGenPaper:
        """Load paper data from json file"""
        documents = load_image_paths(
            example_id=example_id, mapper=self.paper_image_paths_mapper, max_image_chunks=self.num_chunks
        )
        figures = load_image_paths(
            example_id=example_id, mapper=self.paper_figure_paths_mapper, max_image_chunks=self.num_chunks
        )
        tables = load_image_paths(
            example_id=example_id, mapper=self.paper_table_paths_mapper, max_image_chunks=self.num_chunks
        )

        # text info
        mmd_text: str = open(self.path_registry.paper.mmd_dir / f"{example_id}.mmd").read()

        # figs and tabs bbox info
        canvas_info = self.paper_example_id2canvas[example_id]
        layout = annotation_to_paper_layout(
            self.paper_example_id2bbox[example_id], canvas_width=canvas_info.width, canvas_height=canvas_info.height
        )

        return SciPostGenPaper(
            layout=layout,
            textInfo=parse_mmd(mmd_text=mmd_text),
            documents=documents,
            figures=figures,
            tables=tables,
        )

    def _load_poster(self, example_id: str) -> SciPostGenPoster:
        """Load poster data from json file"""
        poster_canvas = load_image_paths(
            example_id=example_id, mapper=self.poster_paths_mapper, max_image_chunks=1
        )
        assert len(poster_canvas) == 1, f"Expected one poster canvas for {example_id}, got {len(poster_canvas)}"
        poster_canvas = poster_canvas[0]  # get the first (and only) canvas

        if len(self.poster_layout_paths_mapper.keys()) > 0:
            layout_canvas = load_image_paths(
                example_id=example_id, mapper=self.poster_layout_paths_mapper, max_image_chunks=1
            )
            assert len(layout_canvas) == 1, f"Expected one layout canvas for {example_id}, got {len(layout_canvas)}"
            layout_canvas = layout_canvas[0]  # get the first (and only) layout canvas
        else:
            layout_canvas = None

        figures = load_image_paths(
            example_id=example_id, mapper=self.poster_figure_paths_mapper, max_image_chunks=self.num_chunks
        )
        tables = load_image_paths(
            example_id=example_id, mapper=self.poster_table_paths_mapper, max_image_chunks=self.num_chunks
        )

        canvas_info = self.poster_example_id2canvas[example_id]
        ocr_document: OCRDocument = self.ocr_decoder.decode(
            open(self.poster_example_id2ocr_path[example_id], "rb").read()
        )
        assert len(ocr_document.pages) == 1
        layout: HTMLLayout = annotation_to_poster_layout(
            self.poster_example_id2bbox[example_id], canvas_width=canvas_info.width, canvas_height=canvas_info.height, ocr_documents=ocr_document
        )
        layout_silver: HTMLLayout = annotation_to_poster_layout(
            self.poster_example_id2bbox_silver[example_id], canvas_width=canvas_info.width, canvas_height=canvas_info.height, ocr_documents=ocr_document
        )

        return SciPostGenPoster(
            layout=layout,
            layout_silver=layout_silver,
            poster_canvas=poster_canvas,
            layout_canvas=layout_canvas,
            figures=figures,
            tables=tables
        )

    def __len__(self):
        return len(self.example_ids)

    def _load_images(self, image_infos: Union[SciPostGenImageInfo, list[SciPostGenImageInfo]]) -> list[BatchFeature]:
        """Load images from the given image paths."""
        if not isinstance(image_infos, list):
            image_infos = [image_infos]
        images = []
        for image_info in image_infos:
            image = Image.open(image_info.image)
            if image.mode == "P":
                image = image.convert("RGBA").convert("RGB")
            else:
                image = image.convert("RGB")
            image = self.image_processor(image, return_tensors="pt")
            images.append(image)
        return images

    def _encode_text(self, sections: list[str]) -> BatchFeature:
            # Convert paper text to input_ids and attention_mask
            sections = sections[:self.num_chunks]   # truncate chunks
            while len(sections) < self.num_chunks:  # pad chunks
                sections.append("")
            return self.text_tokenizer(
                sections,
                return_tensors="pt",
                truncation=True,
                padding=PaddingStrategy.MAX_LENGTH,
                max_length=self.max_seq_length
            )

    def _encode_ocr_document(self, example_id: str, num_chunks: int, canvas_width: int, canvas_height: int) -> BatchFeature:
        """Encode OCR document for the given example_id."""
        ocr_document: OCRDocument = self.ocr_decoder.decode(
            open(self.paper_example_id2ocr_path[example_id], "rb").read()
        )  # load OCR document
        chunked_texts = []
        chunked_bboxes = []
        for page_idx, page in enumerate(ocr_document.pages):
            if page_idx >= num_chunks:
                break
            texts = []
            bboxes = []
            for word in page.words:
                if not word.content.strip():
                    continue

                poly = word.polygon
                if not poly or len(poly) < 4 or len(poly) % 2 != 0:
                    continue

                x0, y0 = min(poly[::2]), min(poly[1::2])
                x1, y1 = max(poly[::2]), max(poly[1::2])

                # rescale to 1000px for LayoutLMv3
                x0, y0, x1, y1 = MAX_BBOX_SIZE * x0 / canvas_width, MAX_BBOX_SIZE * y0 / canvas_height, MAX_BBOX_SIZE * x1 / canvas_width, MAX_BBOX_SIZE * y1 / canvas_height

                texts.append(word.content)
                bboxes.append([x0, y0, x1, y1])  # [left, top, right, bottom]

            assert len(texts) == len(bboxes), f"Texts and bboxes length mismatch for {example_id} page {page_idx}"
            chunked_texts.append(texts)
            chunked_bboxes.append(bboxes)

        # Pad chunked texts and bboxes to num_chunks
        pad_length = num_chunks - len(chunked_texts)
        if pad_length > 0:
            chunked_texts.extend([[]] * pad_length)
            chunked_bboxes.extend([[]] * pad_length)

        return self.text_tokenizer(
            text=chunked_texts,
            boxes=chunked_bboxes,
            return_tensors="pt",
            truncation=True,
            padding=PaddingStrategy.MAX_LENGTH,
            max_length=self.max_seq_length,
        )

    def _encode_layout_bbox(self, layout: HTMLLayout, canvas_width: Union[int, float], canvas_height: Union[int, float]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        category_type_ids = []
        bboxes = []
        attention_mask = [True] * len(layout.layoutBlocks) + [False] * (self.max_seq_length - len(layout.layoutBlocks))
        for block in layout.layoutBlocks:
            category_type_id = int(block.typeId) + 1 # 1-indexed for padding
            # normalize bounding box by canvas size
            normed_bbox = block.layoutStyle.bbox.normalized_bbox(width=canvas_width, height=canvas_height)
            # convert xywh -> ltrb
            x0, y0, x1, y1 = convert_xywh_to_ltrb(bbox=normed_bbox)
            # rescale to 1000px, clipping 1000 -> 999
            x0 = min(int(MAX_BBOX_SIZE * x0), MAX_BBOX_SIZE - 1)
            y0 = min(int(MAX_BBOX_SIZE * y0), MAX_BBOX_SIZE - 1)
            x1 = min(int(MAX_BBOX_SIZE * x1), MAX_BBOX_SIZE - 1)
            y1 = min(int(MAX_BBOX_SIZE * y1), MAX_BBOX_SIZE - 1)

            category_type_ids.append(category_type_id)
            bboxes.append([x0, y0, x1, y1])
        assert len(category_type_ids) == len(bboxes), "Category type IDs and bounding boxes length mismatch."

        # Truncate to max_seq_length
        if len(category_type_ids) > self.max_seq_length:
            category_type_ids = category_type_ids[:self.max_seq_length]
            bboxes = bboxes[:self.max_seq_length]

        # Pad category_type_ids and bboxes to max length
        pad_length = self.max_seq_length - len(category_type_ids)
        if pad_length > 0:
            category_type_ids.extend(
                [0] * pad_length
            )  # (len(ID2LABEL_SCIPOSTGEN) + 1) == 6, for padding
            bboxes.extend(
                [[0, 0, 0, 0]] * pad_length
            )  # Padding for bounding boxes

        return (
            torch.tensor(category_type_ids, dtype=torch.long),
            torch.tensor(bboxes, dtype=torch.long),
            torch.tensor(attention_mask, dtype=torch.bool)
        )

    def __getitem__(self, idx: int) -> dict:
        # NOTE: lazy-load paper and poster data
        example_id = self.example_ids[idx]
        dataset_paper = self._load_paper(
            example_id=example_id,
        )
        dataset_poster = self._load_poster(
            example_id=example_id,
        )
        metadata = SciPostGen(
            example_id=example_id,
            paper=dataset_paper,
            poster=dataset_poster,
        )

        if self.metadata_only:
            # In retrieval mode, we return metadata only
            return {
                "example_id": example_id,
                "metadata": metadata,
            }
        else:
            if isinstance(self.text_tokenizer, DebertaV2Tokenizer):
                text_encoding = self._encode_text(sections=dataset_paper.textInfo.sections)
            elif isinstance(self.text_tokenizer, LayoutLMv3Tokenizer):
                text_encoding = self._encode_ocr_document(
                    example_id=example_id, num_chunks=self.num_chunks, canvas_width=dataset_paper.layout.canvasWidth, canvas_height=dataset_paper.layout.canvasHeight
                )

            paper_category_type_ids, paper_bboxes, paper_attention_mask = self._encode_layout_bbox(
                layout=dataset_paper.layout,
                canvas_width=dataset_paper.layout.canvasWidth,
                canvas_height=dataset_paper.layout.canvasHeight
            )

            layout_category_type_ids, layout_bboxes, layout_attention_mask = self._encode_layout_bbox(
                layout=dataset_poster.layout,
                canvas_width=dataset_poster.layout.canvasWidth,
                canvas_height=dataset_poster.layout.canvasHeight
            )

            return {
                "example_id": example_id,
                "text":{
                    "input_ids": text_encoding["input_ids"],             # (num_chunks, seq_len)
                    "attention_mask": text_encoding["attention_mask"],   # (num_chunks, seq_len)
                    "bbox": text_encoding.get("bbox", None),             # (num_chunks, seq_len, 4) if available
                },
                "image": {
                    "paper_documents": self._load_images(metadata.paper.documents),  # (num_chunks, image_tensor)
                    "paper_figures": self._load_images(metadata.paper.figures),
                    "paper_tables": self._load_images(metadata.paper.tables),
                    "poster_canvas": self._load_images(metadata.poster.poster_canvas),  # (1, image_tensor)
                    "poster_layout": self._load_images(metadata.poster.layout_canvas),  # (1, image_tensor)
                },
                "paper": {
                    "category_type_ids": paper_category_type_ids,  # (num_paper_blocks,)
                    "bboxes": paper_bboxes,                        # (num_paper_blocks, 4)
                    "attention_mask": paper_attention_mask,        # (num_paper_blocks,)
                },
                "layout": {
                    "category_type_ids": layout_category_type_ids,  # (num_layout_blocks,)
                    "bboxes": layout_bboxes,                     # (num_layout_blocks, 4)
                    "attention_mask": layout_attention_mask,        # (num_layout_blocks,)
                },
                "metadata": metadata,
            }
