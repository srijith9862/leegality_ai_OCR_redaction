"""Image preprocessing.

There are two separate parts:

* Optional steps that may make text easier to read: grayscale, scaling and
  sharpening. They are off by default. Any function that takes and returns an RGB
  image can be added as a new step.
* The resizing, padding and normalisation that the models always need.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import cv2
import numpy as np
from PIL import Image

from .image_io import check_rgb

Step = Callable[[np.ndarray], np.ndarray]


def grayscale() -> Step:
    """Remove colour, but keep three channels because the models need them."""

    def apply(image: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)

    return apply


def scale(factor: float) -> Step:
    """Resize both sides by ``factor`` (above 0 and up to 4)."""
    if not 0 < factor <= 4:
        raise ValueError("scale factor must be above 0 and no more than 4")

    def apply(image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        size = (max(1, round(width * factor)), max(1, round(height * factor)))
        interpolation = cv2.INTER_AREA if factor < 1 else cv2.INTER_CUBIC
        return cv2.resize(image, size, interpolation=interpolation)

    return apply


def sharpen(amount: float = 1.0, sigma: float = 1.0) -> Step:
    """Sharpen edges with an unsharp mask."""
    if amount < 0 or sigma <= 0:
        raise ValueError("amount must be 0 or more, and sigma must be above 0")

    def apply(image: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(image, (0, 0), sigma)
        return cv2.addWeighted(image, 1 + amount, blurred, -amount, 0)

    return apply


class Preprocessor:
    """Run optional steps in order. With no steps, the image is unchanged."""

    def __init__(self, steps: Sequence[Step] = ()) -> None:
        self.steps = tuple(steps)

    def __bool__(self) -> bool:
        return bool(self.steps)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        for step in self.steps:
            image = step(image)
            check_rgb(image)
        return image


def input_layout(
    height: int, width: int, size: tuple[int, int], *, symmetric_padding: bool
) -> tuple[int, int, int, int]:
    """Where a resized image sits in the model input: top, left, height and width.

    The image keeps its aspect ratio and fills one dimension, as in docTR. The rest is
    padding, split between both sides when ``symmetric_padding`` is true.
    """
    target_height, target_width = size
    ratio = height / width
    target_ratio = target_height / target_width
    if ratio == target_ratio:
        new_height, new_width = target_height, target_width
    elif ratio > target_ratio:
        new_height, new_width = target_height, max(int(target_height / ratio), 1)
    else:
        new_height, new_width = max(int(target_width * ratio), 1), target_width
    top = left = 0
    if symmetric_padding:
        top = math.ceil((target_height - new_height) / 2)
        left = math.ceil((target_width - new_width) / 2)
    return top, left, new_height, new_width


def to_model_input(
    image: np.ndarray,
    size: tuple[int, int],
    mean: np.ndarray,
    std: np.ndarray,
    *,
    symmetric_padding: bool,
) -> np.ndarray:
    """Resize, pad with black and normalise to a (3, height, width) float array.

    This follows docTR. Pillow's bilinear resize is used because, like docTR's, it
    smooths the image when making it smaller.
    """
    target_height, target_width = size
    height, width = image.shape[:2]
    top, left, new_height, new_width = input_layout(
        height, width, size, symmetric_padding=symmetric_padding
    )
    resized = np.asarray(
        Image.fromarray(image).resize((new_width, new_height), Image.Resampling.BILINEAR)
    )
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    canvas[top : top + new_height, left : left + new_width] = resized
    return ((canvas.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1)
