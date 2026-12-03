"""Safe PNG decoding and encoding. Works with bytes only, never file paths."""

from __future__ import annotations

import io
import struct

import numpy as np
from PIL import Image

from .types import ImageError, ImageTooLargeError

DEFAULT_MAX_PIXELS = 40_000_000
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def decode_png(data: bytes, max_pixels: int = DEFAULT_MAX_PIXELS) -> np.ndarray:
    """Decode a PNG to RGB, with transparent areas placed on white.

    The size in the header is checked before Pillow opens the file, so no pixels are
    decoded for an image that is too large, and Pillow's own size warning does not
    appear for sizes this limit allows.
    """
    _check_header_size(data, max_pixels)
    try:
        with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
            _check_size(*image.size, max_pixels)
            image.load()
            return _to_rgb(image)
    except (ImageError, MemoryError):
        raise
    except Image.DecompressionBombError as error:
        raise ImageTooLargeError("image is too large") from error
    except Exception as error:  # Pillow raises several error types for damaged files
        raise ImageError("not a valid PNG image") from error


def _check_header_size(data: bytes, max_pixels: int) -> None:
    """Read the width and height from the PNG header (IHDR), if it is there."""
    if data[:8] == PNG_SIGNATURE and data[12:16] == b"IHDR" and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        _check_size(width, height, max_pixels)


def _check_size(width: int, height: int, max_pixels: int) -> None:
    if width * height > max_pixels:
        raise ImageTooLargeError(
            f"image is too large: {width} x {height} pixels (limit: {max_pixels:,} pixels)"
        )


def _to_rgb(image: Image.Image) -> np.ndarray:
    if image.mode.startswith("I"):
        # Pillow would clip 16-bit grayscale to 255, so scale it to 8 bits instead.
        raw = np.asarray(image).astype(np.int64)
        gray = ((np.clip(raw, 0, 65_535) + 128) // 257).astype(np.uint8)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
        transparent = image.info.get("transparency")
        if isinstance(transparent, int):
            rgb[raw == transparent] = 255  # placed on white, like other transparent images
        return rgb
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white, rgba)
    return np.array(image.convert("RGB"), dtype=np.uint8)


def encode_png(image: np.ndarray) -> bytes:
    check_rgb(image)
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def check_rgb(image: np.ndarray) -> None:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) < 1
    ):
        raise ImageError("expected a non-empty RGB image: uint8 with shape (height, width, 3)")
