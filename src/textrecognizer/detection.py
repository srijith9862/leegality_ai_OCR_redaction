"""Find text regions.

``TextDetector`` is the only detection interface used by the rest of the engine, so
another detector can be swapped in without changing recognition or redaction.
"""

from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np
import pyclipper

from .config import DetectorConfig
from .preprocessing import input_layout, to_model_input
from .runtime import RuntimeOptions, check_model_shapes, create_session
from .types import Detection


class TextDetector(Protocol):
    def detect(self, image: np.ndarray) -> Detection: ...


class OnnxTextDetector:
    """Run docTR's ``fast_base`` in ONNX Runtime, with matching postprocessing.

    The model runs once per image. Its text probability map is used twice: at the
    normal threshold for reading, and at a lower threshold for redaction.
    """

    def __init__(
        self,
        config: DetectorConfig,
        redaction_threshold: float,
        runtime: RuntimeOptions | None = None,
    ) -> None:
        self.config = config
        self.redaction_threshold = redaction_threshold
        self._session = create_session(config.path, config.sha256, runtime)
        check_model_shapes(self._session, config.path.name, config.input_size)

    def detect(self, image: np.ndarray) -> Detection:
        probability = self.probability_map(image)
        height, width = image.shape[:2]
        words = find_boxes(
            probability,
            self.config.binary_threshold,
            self.config.box_threshold,
            self.config.unclip_ratio,
        )
        loose = find_boxes(
            probability,
            min(self.redaction_threshold, self.config.binary_threshold),
            min(self.redaction_threshold, self.config.box_threshold),
            self.config.unclip_ratio,
        )
        words = remove_padding(words, height, width, self.config.input_size)
        loose = remove_padding(loose, height, width, self.config.input_size)
        # Always include the normal regions, so a lower threshold can only add to them.
        return Detection(words=words, redaction=np.concatenate([words, loose]))

    def probability_map(self, image: np.ndarray) -> np.ndarray:
        pixels = to_model_input(
            image,
            self.config.input_size,
            self.config.mean,
            self.config.std,
            symmetric_padding=True,
        )
        # Pooling and sigmoid are already part of the exported model.
        return self._session.run(None, {"pixels": pixels[None]})[0][0, 0]


def find_boxes(
    probability: np.ndarray,
    binary_threshold: float,
    box_threshold: float,
    unclip_ratio: float,
) -> np.ndarray:
    """Turn a probability map into (N, 4) boxes, as fractions of the padded input.

    This follows docTR's FAST postprocessing for straight boxes.
    """
    height, width = probability.shape
    bitmap = cv2.morphologyEx(
        (probability >= binary_threshold).astype(np.uint8),
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8),
    )
    contours, _ = cv2.findContours(bitmap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[list[float]] = []
    for contour in contours:
        if np.any(np.ptp(contour[:, 0], axis=0) < 2):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        score = probability[y : min(y + h, height - 1) + 1, x : min(x + w, width - 1) + 1].mean()
        if score < box_threshold:
            continue
        expanded = _expand(x, y, w, h, unclip_ratio)
        if expanded is None:
            continue
        x, y, w, h = expanded
        boxes.append([x / width, y / height, (x + w) / width, (y + h) / height])
    if not boxes:
        return np.zeros((0, 4), dtype=np.float64)
    return np.clip(np.asarray(boxes, dtype=np.float64), 0, 1)


def _expand(
    x: int, y: int, w: int, h: int, unclip_ratio: float
) -> tuple[int, int, int, int] | None:
    """Undo the shrinking that the detector was trained with."""
    points = [[x, y], [x, y + h], [x + w, y + h], [x + w, y]]
    distance = w * h * unclip_ratio / (2 * (w + h))
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(points, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    paths = offset.Execute(distance)
    if not paths:
        return None
    left, top, width, height = cv2.boundingRect(np.asarray(max(paths, key=len), dtype=np.int32))
    return int(left), int(top), int(width), int(height)


def remove_padding(
    boxes: np.ndarray, height: int, width: int, input_size: tuple[int, int] = (1024, 1024)
) -> np.ndarray:
    """Convert fractions of the padded model input to fractions of the image.

    This reverses the exact resize and padding used for the input, including rounding.
    Boxes that lie entirely in the padding are dropped.
    """
    top, left, new_height, new_width = input_layout(
        height, width, input_size, symmetric_padding=True
    )
    input_height, input_width = input_size
    boxes = boxes.astype(np.float64)  # a copy
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] * input_width - left) / new_width
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] * input_height - top) / new_height
    boxes = np.clip(boxes, 0, 1)
    return boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]


def to_pixel_boxes(boxes: np.ndarray, height: int, width: int) -> np.ndarray:
    """Return integer (top, left, bottom, right) boxes, rounded outward and clipped.

    The bottom and right edges are exclusive, so ``image[top:bottom, left:right]``
    contains the whole region.
    """
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.int64)
    scaled = boxes * np.array([width, height, width, height])
    # Rounding first stops tiny floating-point errors from adding an extra pixel.
    scaled = np.round(scaled, 6)
    left = np.clip(np.floor(scaled[:, 0]), 0, width - 1)
    top = np.clip(np.floor(scaled[:, 1]), 0, height - 1)
    right = np.clip(np.ceil(scaled[:, 2]), left + 1, width)
    bottom = np.clip(np.ceil(scaled[:, 3]), top + 1, height)
    return np.stack([top, left, bottom, right], axis=1).astype(np.int64)
