import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Union

import msgspec
from torch.utils.data import Dataset

from paper2layout.datasets.utils.path_registry import (
    PaperPath,
    PosterPath,
    SciPostGenPath,
)
from paper2layout.utils.schema import (
    Annotation,
    CanvasInfo,
    Category,
    OCRDocument,
    SciPostGenAnnotation,
)

SPLIT_TYPE = ["train", "dev", "test"]
random.seed(42)  # for reproducibility

class ScipostGenBaseDataset(Dataset):
    def __init__(
            self,
            dataset_root: Union[str, Path],
            split: str,  # NOTE: path/to/scipostgen
            num_chunks: int,    # number of chunks to split text and images
            pool_size: int = -1
            ):
        assert split in SPLIT_TYPE, f"Invalid split: {split}. Must be one of {SPLIT_TYPE}"
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.num_chunks = num_chunks

        self.ocr_decoder = msgspec.json.Decoder(OCRDocument)

        self.path_registry = self._init_paths(dataset_root=self.dataset_root, split=split)

        # load annotations
        self.paper_annotation = self._load_annotations(
            annotation_path=self.path_registry.paper.annotation_file
        )
        self.poster_annotation = self._load_annotations(
            annotation_path=self.path_registry.poster.annotation_file
        )
        self.poster_annotation_silver = self._load_annotations(
            annotation_path=self.path_registry.poster.annotation_file_silver
        )

        # register eid2path mappers for paper/poster images, figures, tables, and annotations
        self._register_mappers()

        # Load example IDs from the split file
        self.example_ids: list[str]
        with open(self.path_registry.id_file, "r", encoding="utf-8") as lines:
            self.example_ids = [line.strip() for line in lines if line.strip()]
        if pool_size > 0:
            # Randomly sample a subset of example IDs if pool_size is specified
            self.example_ids = random.sample(self.example_ids, pool_size)

        # NOTE: a mapper to access paper and poster annotations by example_id
        self.example_id2idx: dict[str, int] = {example_id: idx for idx, example_id in enumerate(self.example_ids)}

    def _init_paths(self, dataset_root: Path, split: str) -> SciPostGenPath:
        paper_root = dataset_root / "paper"
        poster_root = dataset_root / "poster"
        paper_path = PaperPath(
            paper_dir = paper_root,
            paper_image_dir = paper_root / "jpg" / split,
            text_ocr_dir= paper_root / "ocr" / split,
            mmd_dir = paper_root / "mmd" / split,
            figure_dir = paper_root / "figure" / split,
            table_dir = paper_root / "table" / split,
            annotation_file = paper_root / "jpg" / f"{split}_bbox.json"
        )

        layout_image_dir = poster_root / "layout" / split
        if not layout_image_dir.exists():
            layout_image_dir = None

        poster_path = PosterPath(
            poster_dir = poster_root,
            poster_image_dir= poster_root / "png" / split,
            layout_image_dir = layout_image_dir,
            text_ocr_dir = poster_root / "ocr" / split,
            figure_dir = poster_root / "figure" / split,
            table_dir = poster_root / "table" / split,
            annotation_file = poster_root / "png" / f"{split}_bbox.json",
            annotation_file_silver = poster_root / "png" / "silver_test_dev" / f"{split}_bbox.json"
        )
        return SciPostGenPath(
            id_file = dataset_root / f"{split}.txt",
            paper = paper_path,
            poster = poster_path
        )

    def _load_annotations(self, annotation_path: Path) -> SciPostGenAnnotation:
        """Load annotations from json file and convert to SciPostGenTextInfo"""
        raw_annotation = json.load(
            open(
                annotation_path, "r", encoding="utf-8"
            )
        )   # paper or poster raw annotations (for faster loading)

        # remove unused entry
        for annotation in raw_annotation["annotations"]:
            annotation.pop("priority", None)  # poster annotations do not have priority
            annotation.pop("iscrowd", None)
            annotation.pop("segmentation", None)
            annotation.pop("cells", None)
            annotation.pop("azure", None)
            annotation.pop("image_width", None) # paper annotations do not have image_width
            annotation.pop("image_height", None) # paper annotations do not have image_height

        typed_annotation = SciPostGenAnnotation(
            categories=[Category(**category) for category in raw_annotation["categories"]],
            images=[CanvasInfo(**image) for image in raw_annotation["images"]],
            annotations=[Annotation(**annotation) for annotation in raw_annotation["annotations"]],
        )
        return typed_annotation

    def __len__(self):
        raise NotImplementedError("This method should be implemented in subclasses.")

    def __getitem__(self, idx: int):
        raise NotImplementedError("This method should be implemented in subclasses.")

    def _register_mappers(self):
        # indexer for paper bbox annotations
        self.paper_example_id2bbox: dict[str, list[Annotation]] = defaultdict(list)
        for annotation in self.paper_annotation.annotations:
            example_id = Path(annotation.image_name).stem.split("_")[0]
            self.paper_example_id2bbox[example_id].append(annotation)

        self.paper_example_id2canvas: dict[str, CanvasInfo] = {}
        for image in self.paper_annotation.images:
            example_id = Path(image.file_name).stem.split("_")[0]   # e.g. cvpr2024.29206_00.jpg -> cvpr2024.29206
            if example_id not in self.paper_example_id2canvas:
                self.paper_example_id2canvas[example_id] = image
            else:
                p_image = self.paper_example_id2canvas[example_id]
                n_image = image
                assert p_image.width == n_image.width and p_image.height == n_image.height, \
                    f"Paper images {p_image.file_name} and {n_image.file_name} have different sizes"
                continue

        # indexer for poster bbox annotations
        self.poster_example_id2bbox: dict[str, list[Annotation]] = defaultdict(list)
        for annotation in self.poster_annotation.annotations:
            example_id = Path(annotation.image_name).stem.split("_")[0]  # e.g. cvpr2024.29206_section_17.png -> cvpr2024.29206
            self.poster_example_id2bbox[example_id].append(annotation)

        self.poster_example_id2bbox_silver: dict[str, list[Annotation]] = defaultdict(list)
        for annotation in self.poster_annotation_silver.annotations:
            example_id = Path(annotation.image_name).stem.split("_")[0]  # e.g. cvpr2024.29206_section_17.png -> cvpr2024.29206
            self.poster_example_id2bbox_silver[example_id].append(annotation)

        self.poster_example_id2canvas: dict[str, CanvasInfo] = {}
        for image in self.poster_annotation.images:
            example_id = Path(image.file_name).stem # e.g. cvpr2024.29206.jpg -> cvpr2024.29206
            self.poster_example_id2canvas[example_id] = image

        # indexer for paper/poster images
        self.paper_image_paths_mapper: dict[str, list[Path]] = defaultdict(list)
        for file_name in self.path_registry.paper.paper_image_dir.iterdir():
            example_id = file_name.stem.split("_")[0]
            self.paper_image_paths_mapper[example_id].append(file_name)

        self.paper_figure_paths_mapper: dict[str, list[Path]] = defaultdict(list)
        for file_name in self.path_registry.paper.figure_dir.iterdir():
            example_id = file_name.stem.split("_")[0]
            self.paper_figure_paths_mapper[example_id].append(file_name)

        self.paper_table_paths_mapper: dict[str, list[Path]] = defaultdict(list)
        for file_name in self.path_registry.paper.table_dir.iterdir():
            example_id = file_name.stem.split("_")[0]
            self.paper_table_paths_mapper[example_id].append(file_name)

        self.poster_paths_mapper: dict[str, list[Path]] = defaultdict(list)
        for file_name in self.path_registry.poster.poster_image_dir.iterdir():
            example_id = file_name.stem   # e.g. cvpr2024.29206.png -> cvpr2024.29206
            self.poster_paths_mapper[example_id].append(file_name)

        self.poster_layout_paths_mapper: dict[str, list[Path]] = defaultdict(list)
        if self.path_registry.poster.layout_image_dir is not None:
            for file_name in self.path_registry.poster.layout_image_dir.iterdir():
                example_id = file_name.stem  # e.g. cvpr2024.29206.png -> cvpr2024.29206
                self.poster_layout_paths_mapper[example_id].append(file_name)

        self.poster_figure_paths_mapper: dict[str, list[Path]] = defaultdict(list)
        for file_name in self.path_registry.poster.figure_dir.iterdir():
            example_id = file_name.stem.split("_")[0]
            self.poster_figure_paths_mapper[example_id].append(file_name)

        self.poster_table_paths_mapper: dict[str, list[Path]] = defaultdict(list)
        for file_name in self.path_registry.poster.table_dir.iterdir():
            example_id = file_name.stem.split("_")[0]
            self.poster_table_paths_mapper[example_id].append(file_name)

        # indexer for paper/poster text ocr path
        self.paper_example_id2ocr_path: dict[str, Path] = {}
        for file_name in self.path_registry.paper.text_ocr_dir.iterdir():
            example_id = Path(file_name).stem
            if example_id not in self.paper_example_id2ocr_path:
                self.paper_example_id2ocr_path[example_id] = file_name
            else:
                raise ValueError(
                    f"Duplicate OCR file for example_id {example_id}: {self.paper_example_id2ocr_path[example_id]} and {file_name}"
                )
        self.poster_example_id2ocr_path: dict[str, Path] = {}
        for file_name in self.path_registry.poster.text_ocr_dir.iterdir():
            example_id = Path(file_name).stem
            if example_id not in self.poster_example_id2ocr_path:
                self.poster_example_id2ocr_path[example_id] = file_name
            else:
                raise ValueError(
                    f"Duplicate OCR file for example_id {example_id}: {self.poster_example_id2ocr_path[example_id]} and {file_name}"
                )
