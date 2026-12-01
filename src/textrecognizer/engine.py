"""The reusable OCR and redaction engine.

This package works with images in memory. It knows nothing about the CLI or API.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import EngineSettings, load_model_config
from .detection import OnnxTextDetector, TextDetector, to_pixel_boxes
from .image_io import check_rgb
from .preprocessing import Preprocessor
from .recognition import OnnxTextRecogniser, TextRecogniser, extract_crop
from .redaction import Redactor
from .types import OCRResult, WordResult


class OCREngine:
    """Find, read and remove text. Create it once, then reuse it for every image."""

    def __init__(
        self,
        detector: TextDetector,
        recogniser: TextRecogniser,
        settings: EngineSettings | None = None,
    ) -> None:
        settings = settings or EngineSettings()
        self.detector = detector
        self.recogniser = recogniser
        self.preprocessor = Preprocessor(settings.preprocessing)
        self.redactor = Redactor(detector, settings.redaction)

    @classmethod
    def from_pretrained(
        cls, model_directory: str | Path, settings: EngineSettings | None = None
    ) -> OCREngine:
        settings = settings or EngineSettings()
        detector_config, recogniser_config = load_model_config(Path(model_directory))
        return cls(
            OnnxTextDetector(
                detector_config,
                settings.redaction.threshold,
                settings.threads,
                settings.idle_spinning,
            ),
            OnnxTextRecogniser(
                recogniser_config,
                settings.recognition_batch_size,
                settings.threads,
                settings.idle_spinning,
            ),
            settings,
        )

    def process(self, image: np.ndarray) -> OCRResult:
        """Read and redact one RGB image. The input is not changed."""
        check_rgb(image)
        prepared = self.preprocessor(image)
        detection = self.detector.detect(prepared)
        regions = detection.redaction
        if self.preprocessor:
            # Preprocessing can hide text, so also redact what the original shows.
            regions = np.concatenate([regions, self.detector.detect(image).redaction])

        words = self._read_words(prepared, detection.words, *image.shape[:2])
        # Redact the full-resolution original, never the preprocessed copy.
        redacted, mask, warnings = self.redactor.redact(image, regions)
        return OCRResult(words, redacted, warnings, mask)

    def _read_words(
        self, prepared: np.ndarray, boxes: np.ndarray, height: int, width: int
    ) -> list[WordResult]:
        """Read boxes from the prepared image and return original-image coordinates."""
        readings = self.recogniser.read([extract_crop(prepared, box) for box in boxes])
        pixel_boxes = to_pixel_boxes(boxes, height, width)
        words = []
        for index in reading_order(pixel_boxes):
            text, confidence = readings[index]
            if not text:  # still redacted, but there is no word to report
                continue
            top, left, bottom, right = (int(value) for value in pixel_boxes[index])
            words.append(WordResult(text, (top, left, bottom, right), confidence))
        return words


def reading_order(boxes: np.ndarray) -> list[int]:
    """Order (top, left, bottom, right) boxes by line, then from left to right.

    A box joins a line when its vertical centre is within half a box height of the
    line's average centre. Pages with several columns may be in the wrong order.
    """
    if len(boxes) == 0:
        return []
    centres = (boxes[:, 0] + boxes[:, 2]) / 2
    heights = boxes[:, 2] - boxes[:, 0]
    lines: list[list[int]] = []
    for index in np.argsort(centres, kind="stable"):
        if lines:
            current = lines[-1]
            line_centre = centres[current].mean()
            limit = 0.5 * min(heights[index], float(np.median(heights[current])))
            if abs(centres[index] - line_centre) <= limit:
                current.append(int(index))
                continue
        lines.append([int(index)])
    return [index for line in lines for index in sorted(line, key=lambda i: boxes[i, 1])]
