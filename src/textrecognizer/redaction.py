"""Remove every detected text region from an image.

Redaction uses detection only. A word is removed even when it cannot be read.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import RedactionSettings
from .detection import TextDetector, to_pixel_boxes

RESIDUAL_TEXT_WARNING = (
    "text may still be visible: the final check detected {count} possible text region(s)"
)


class Redactor:
    """Mask text regions, inpaint them, then run detection again.

    Regions found by later checks are added to the same mask. The original image is
    then inpainted again, so damage does not build up. Each extra pass also makes every
    masked region larger, because text found again usually means a mask was too small.
    """

    def __init__(self, detector: TextDetector, settings: RedactionSettings) -> None:
        self.detector = detector
        self.settings = settings

    def redact(self, image: np.ndarray, regions: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Return the redacted image and any warnings. The input is not changed.

        ``regions`` is an (N, 4) array of (left, top, right, bottom) fractions.
        """
        redacted = image.copy()
        if len(regions):
            redacted = self._inpaint(image, regions, growth=1)

        # Always check at least once, even when no text was found the first time.
        for extra_pass in range(self.settings.extra_passes + 1):
            remaining = self.detector.detect(redacted).redaction
            if len(remaining) == 0:
                return redacted, []
            if extra_pass == self.settings.extra_passes:
                break
            regions = np.concatenate([regions, remaining])
            redacted = self._inpaint(image, regions, growth=extra_pass + 2)

        # Normal and low-threshold regions overlap, so count separate areas instead.
        count = count_areas(remaining, *image.shape[:2])
        return redacted, [RESIDUAL_TEXT_WARNING.format(count=count)]

    def _inpaint(self, image: np.ndarray, regions: np.ndarray, growth: int) -> np.ndarray:
        mask = build_mask(
            regions,
            *image.shape[:2],
            expand_ratio=self.settings.expand_ratio * growth,
            min_expand=self.settings.min_expand * growth,
        )
        if mask.all():
            # Inpainting needs some unmasked pixels. With none left, use plain white.
            return np.full_like(image, 255)
        return cv2.inpaint(image, mask, self.settings.inpaint_radius, cv2.INPAINT_TELEA)


def build_mask(
    regions: np.ndarray, height: int, width: int, *, expand_ratio: float, min_expand: int
) -> np.ndarray:
    """Return a mask (255 = remove) that covers each region and a margin around it.

    The margin depends on the shorter side, so it suits both wide and tall regions.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    for top, left, bottom, right in to_pixel_boxes(regions, height, width):
        shorter_side = min(bottom - top, right - left)
        margin = max(min_expand, int(np.ceil(shorter_side * expand_ratio)))
        mask[
            max(top - margin, 0) : min(bottom + margin, height),
            max(left - margin, 0) : min(right + margin, width),
        ] = 255
    return mask


def count_areas(regions: np.ndarray, height: int, width: int) -> int:
    """Count separate areas, treating overlapping regions as one."""
    mask = build_mask(regions, height, width, expand_ratio=0, min_expand=0)
    return cv2.connectedComponents(mask)[0] - 1  # exclude the background
