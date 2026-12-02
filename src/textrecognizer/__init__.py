"""Reusable OCR and text redaction engine.

Example:
    from textrecognizer import OCREngine, decode_png

    engine = OCREngine.from_pretrained("models")
    result = engine.process(decode_png(png_bytes))
"""

from .config import EngineSettings, RedactionSettings
from .engine import OCREngine
from .image_io import decode_png, encode_png
from .runtime import RuntimeOptions
from .types import (
    ImageError,
    ImageTooLargeError,
    ModelError,
    OCRResult,
    TextRecognizerError,
    WordResult,
)

__all__ = [
    "EngineSettings",
    "ImageError",
    "ImageTooLargeError",
    "ModelError",
    "OCREngine",
    "OCRResult",
    "RedactionSettings",
    "RuntimeOptions",
    "TextRecognizerError",
    "WordResult",
    "decode_png",
    "encode_png",
]
