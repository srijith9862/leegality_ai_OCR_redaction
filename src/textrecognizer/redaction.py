"""Remove every detected text region from an image.

Redaction uses detection only. A word is removed even when it cannot be read.
"""

from __future__ import annotations

import cv2
import numpy as np

from .config import RedactionSettings
from .detection import TextDetector, to_pixel_boxes
from .views import VIEWS, find_regions

RESIDUAL_TEXT_WARNING = (
    "text may still be visible: the final check detected {count} possible text region(s)"
)


class Redactor:
    """Mask text regions, inpaint them, then run detection again.

    Regions found by later checks are added to the same mask. The original image is
    then inpainted again, so damage does not build up. Regions found again get a larger
    margin each time, because the last one was probably too small. Other regions keep
    their original margin.
    """

    def __init__(self, detector: TextDetector, settings: RedactionSettings) -> None:
        self.detector = detector
        self.settings = settings

    def redact(
        self, image: np.ndarray, regions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """Return the redacted image, final mask and any warnings.

        ``regions`` are (left, top, right, bottom) fractions that the normal check has
        already found. Any extra views are added here. The input is not changed.
        """
        views, check_views = self._views(regions, *image.shape[:2])
        extra = [VIEWS[name](self.detector, image) for name in views]
        regions = np.concatenate([regions, *extra])
        mask = self._mask(regions, image, growth=1)
        redacted = self._inpaint(image, mask)

        # Always check at least once, even when no text was found the first time.
        for extra_pass in range(self.settings.extra_passes + 1):
            remaining = find_regions(self.detector, redacted, check_views)
            if len(remaining) == 0:
                return redacted, mask, []
            if extra_pass == self.settings.extra_passes:
                break
            mask = np.maximum(mask, self._mask(remaining, image, growth=extra_pass + 2))
            redacted = self._inpaint(image, mask)

        # Normal and low-threshold regions overlap, so count separate areas instead.
        count = count_areas(remaining, *image.shape[:2])
        return redacted, mask, [RESIDUAL_TEXT_WARNING.format(count=count)]

    def _views(
        self, regions: np.ndarray, height: int, width: int
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The extra views to use before redaction, and in repeat checks."""
        settings = self.settings
        if max(height, width) < settings.views_min_size:
            return (), ()
        views = settings.views
        checks = views if settings.recheck_with_views else ()
        limit = settings.tiles_above
        if limit is not None and max(height, width) > limit:
            views = views if "tiles" in views else (*views, "tiles")
            checks = checks if "tiles" in checks else (*checks, "tiles")
        return views, checks

    def _mask(self, regions: np.ndarray, image: np.ndarray, growth: int) -> np.ndarray:
        return build_mask(
            regions,
            *image.shape[:2],
            expand_ratio=self.settings.expand_ratio * growth,
            min_expand=self.settings.min_expand * growth,
            margin_cap=self.settings.margin_cap,
        )

    def _inpaint(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if not mask.any():
            return image.copy()
        if mask.all():
            # Inpainting needs some unmasked pixels. With none left, use plain white.
            return np.full_like(image, 255)
        return cv2.inpaint(image, mask, self.settings.inpaint_radius, cv2.INPAINT_TELEA)


def build_mask(
    regions: np.ndarray,
    height: int,
    width: int,
    *,
    expand_ratio: float,
    min_expand: int,
    margin_cap: float | None = None,
) -> np.ndarray:
    """Return a mask (255 = remove) that covers each region and a margin around it.

    The margin depends on the shorter side, so it suits both wide and tall regions. With
    ``margin_cap``, that side counts as at most ``margin_cap`` times the median shorter
    side of all the regions, so a box that joins several lines does not get a huge margin.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    boxes = to_pixel_boxes(regions, height, width)
    sides = np.minimum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])
    cap = margin_cap * float(np.median(sides)) if margin_cap and len(sides) else np.inf
    for (top, left, bottom, right), shorter_side in zip(boxes, sides, strict=True):
        margin = max(min_expand, int(np.ceil(min(shorter_side, cap) * expand_ratio)))
        mask[
            max(top - margin, 0) : min(bottom + margin, height),
            max(left - margin, 0) : min(right + margin, width),
        ] = 255
    return mask


def count_areas(regions: np.ndarray, height: int, width: int) -> int:
    """Count separate areas, treating overlapping regions as one."""
    mask = build_mask(regions, height, width, expand_ratio=0, min_expand=0)
    return cv2.connectedComponents(mask)[0] - 1  # exclude the background
