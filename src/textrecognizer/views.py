"""Look for text in changed copies of a page, to find text the normal check may miss.

Each view returns redaction regions as (left, top, right, bottom) fractions of the
original image. Views are used only for redaction, never for reading words.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cv2
import numpy as np

from .detection import TextDetector

BORDER = 0.10  # padding added to each side, as a fraction of that dimension
TILE_SIZE = 0.60  # fraction of the page's width and height, so 2 x 2 tiles overlap by 20%

View = Callable[[TextDetector, np.ndarray], np.ndarray]


def rotated(detector: TextDetector, image: np.ndarray) -> np.ndarray:
    """Turn the page 90 degrees anticlockwise, which can help find sideways text."""
    boxes = detector.detect(np.ascontiguousarray(np.rot90(image))).redaction
    left, top, right, bottom = boxes.T
    # A point (x, y) on the page is at (y, 1 - x) after the turn. This reverses it.
    return np.stack([1 - bottom, left, 1 - top, right], axis=1)


def padded(detector: TextDetector, image: np.ndarray) -> np.ndarray:
    """Add a plain border, which can help find text cut off by the page edge."""
    height, width = image.shape[:2]
    pad_y, pad_x = max(round(height * BORDER), 1), max(round(width * BORDER), 1)
    # Copying edge pixels outward would stretch cut-off letters, so use one colour.
    colour = [float(value) for value in np.median(image, axis=(0, 1))]
    larger = cv2.copyMakeBorder(
        image, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=colour
    )
    boxes = detector.detect(larger).redaction
    scale = np.array([larger.shape[1], larger.shape[0]] * 2)
    offset = np.array([pad_x, pad_y] * 2)
    return _keep_visible((boxes * scale - offset) / np.array([width, height] * 2))


def tiles(detector: TextDetector, image: np.ndarray) -> np.ndarray:
    """Check four overlapping parts, so small text is larger in the model's input."""
    height, width = image.shape[:2]
    tile_height = min(max(round(height * TILE_SIZE), 1), height)
    tile_width = min(max(round(width * TILE_SIZE), 1), width)
    found = []
    for top in sorted({0, height - tile_height}):
        for left in sorted({0, width - tile_width}):
            tile = image[top : top + tile_height, left : left + tile_width]
            boxes = detector.detect(tile).redaction
            scale = np.array([tile_width, tile_height] * 2)
            offset = np.array([left, top] * 2)
            found.append((boxes * scale + offset) / np.array([width, height] * 2))
    return _keep_visible(np.concatenate(found))


VIEWS: dict[str, View] = {"rotated": rotated, "padded": padded, "tiles": tiles}


def find_regions(
    detector: TextDetector, image: np.ndarray, views: Sequence[str] = ()
) -> np.ndarray:
    """Return regions from the normal check plus every chosen view."""
    regions = [detector.detect(image).redaction]
    regions.extend(VIEWS[name](detector, image) for name in views)
    return np.concatenate(regions)


def _keep_visible(boxes: np.ndarray) -> np.ndarray:
    """Clip boxes to the page and drop any that are completely outside it."""
    boxes = np.clip(boxes, 0, 1)
    return boxes[(boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])]
