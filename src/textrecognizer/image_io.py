"""Safe PNG decoding and encoding. Works with bytes only, never file paths."""

from __future__ import annotations

import io
import warnings

import numpy as np
from PIL import Image

from .types import ImageError, ImageTooLargeError

DEFAULT_MAX_PIXELS = 40_000_000


def decode_png(data: bytes, max_pixels: int = DEFAULT_MAX_PIXELS) -> np.ndarray:
    """Decode a PNG to RGB, with transparent areas placed on white.

    The size in the header is checked before any pixels are decoded.
    """
    try:
        with warnings.catch_warnings():
            # The max_pixels check below replaces Pillow's size warning.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data), formats=["PNG"]) as image:
                width, height = image.size
                if width * height > max_pixels:
                    raise ImageTooLargeError(
                        f"image is too large: {width} x {height} pixels "
                        f"(limit: {max_pixels:,} pixels)"
                    )
                image.load()
                return _to_rgb(image)
    except ImageError:
        raise
    except Image.DecompressionBombError as error:
        raise ImageTooLargeError("image is too large") from error
    except Exception as error:  # Pillow raises several error types for damaged files
        raise ImageError("not a valid PNG image") from error


def _to_rgb(image: Image.Image) -> np.ndarray:
    if image.mode.startswith("I"):
        # Pillow would clip 16-bit grayscale to 255, so scale it to 8 bits instead.
        gray = np.clip(np.asarray(image).astype(np.int64), 0, 65_535)
        gray = ((gray + 128) // 257).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2)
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
