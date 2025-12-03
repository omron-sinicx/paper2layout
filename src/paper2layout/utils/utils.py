from dataclasses import dataclass
from typing import Union

import torch
from dataclasses_json import DataClassJsonMixin, LetterCase, config


class CamelCaseDataClassJsonMixin(DataClassJsonMixin):
    dataclass_json_config = config(letter_case=LetterCase.CAMEL)["dataclasses_json"]  # type: ignore

@dataclass(frozen=True)
class BoundingBox(CamelCaseDataClassJsonMixin):
    left: float
    top: float
    width: float
    height: float

    def normalized_bbox(self, width: Union[int, float], height: Union[int, float]) -> tuple[float, float, float, float]:
        return (
            float(self.left / width),
            float(self.top / height),
            float(self.width / width),
            float(self.height / height),
        )

    def rescale(self, scale_x: float, scale_y: float) -> "BoundingBox":
        """Rescale the bounding box by the given scale factors."""
        return BoundingBox(
            left=self.left * scale_x,
            top=self.top * scale_y,
            width=self.width * scale_x,
            height=self.height * scale_y,
        )

def convert_xywh_to_ltrb(bbox: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Convert bounding box format from [x, y, w, h] to [l, t, r, b]

    Args:
        bbox (np.ndarray): bounding box in [x, y, w, h]

    Returns:
        np.ndarray: bounding box in [l, t, r, b]
    """
    x, y, w, h = bbox
    left = x
    top = y
    right = x + w
    bottom = y + h
    return (left, top, right, bottom)

def print_model(model: torch.nn.Module, show_structure: bool = True, show_parameters: bool = True) -> None:
    if show_structure:
        print("=== Model Structure ===")
        print(model)

    if show_parameters:
        print("\n=== Model Parameters ===")
        for name, param in model.named_parameters():
            print(f"{name:60} | shape: {str(tuple(param.shape)):20} | requires_grad: {param.requires_grad}")

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"\nTotal parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

