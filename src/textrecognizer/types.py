"""Public result types and errors."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class TextRecognizerError(Exception):
    """Base class for expected engine errors."""


class ImageError(TextRecognizerError):
    """The input image is missing, invalid or too large."""


class ImageTooLargeError(ImageError):
    """The image has more pixels than the limit."""


class ModelError(TextRecognizerError):
    """The model files or their settings are missing or do not match."""


@dataclass(frozen=True)
class WordResult:
    word: str
    bounding_box: tuple[int, int, int, int]  # top, left, bottom, right
    confidence: float = 0.0  # internal only; not included in the JSON output

    def to_dict(self) -> dict[str, object]:
        """Return only the two fields required by the brief."""
        return {"word": self.word, "bounding_box": list(self.bounding_box)}


@dataclass(frozen=True)
class OCRResult:
    words: list[WordResult]
    redacted_image: np.ndarray  # RGB, uint8, same size as the input
    warnings: list[str] = field(default_factory=list)
    redaction_mask: np.ndarray | None = None  # 255 where the image was redacted

    def words_as_dicts(self) -> list[dict[str, object]]:
        return [word.to_dict() for word in self.words]


@dataclass(frozen=True)
class Detection:
    """Text regions as (left, top, right, bottom), each a fraction from 0 to 1.

    Fractions still apply when preprocessing changes the image size.
    """

    words: np.ndarray  # (N, 4): regions to read
    redaction: np.ndarray  # (M, 4): regions to remove, whether or not they can be read
