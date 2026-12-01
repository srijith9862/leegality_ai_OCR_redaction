"""Read the text in word crops."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from .config import RecogniserConfig
from .preprocessing import to_model_input
from .runtime import check_model_shapes, create_session

# These match docTR. Very wide crops would be squashed too much at 32 x 128, so they
# are read in overlapping parts and then joined.
MAX_ASPECT_RATIO = 8
PART_ASPECT_RATIO = 6
PART_OVERLAP = 0.5


class TextRecogniser(Protocol):
    """The only recognition interface used by the rest of the engine."""

    def read(self, crops: Sequence[np.ndarray]) -> list[tuple[str, float]]: ...


class OnnxTextRecogniser:
    """Run the CRNN in ONNX Runtime and decode its output with greedy CTC."""

    def __init__(
        self,
        config: RecogniserConfig,
        batch_size: int = 64,
        threads: int | None = None,
        idle_spinning: bool = True,
    ) -> None:
        self.config = config
        self.batch_size = batch_size
        self._session = create_session(config.path, threads, config.sha256, idle_spinning)
        check_model_shapes(
            self._session, config.path.name, config.input_size, config.blank_index + 1
        )

    def read(self, crops: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        """Return the text and confidence for each crop, in the same order."""
        parts: list[np.ndarray] = []
        layout: list[tuple[int, int, float]] = []  # first part, number of parts, last overlap
        for crop in crops:
            pieces, last_overlap = split_wide_crop(crop)
            layout.append((len(parts), len(pieces), last_overlap))
            parts.extend(pieces)
        readings = self._read_parts(parts)

        results = []
        for start, count, last_overlap in layout:
            group = readings[start : start + count]
            if count == 1:
                results.append(group[0])
                continue
            text = group[0][0]
            for index, (next_text, _) in enumerate(group[1:], start=1):
                overlap = last_overlap if index == count - 1 else PART_OVERLAP
                text = join_text(text, next_text, overlap)
            scores = [score for part, score in group if part]
            results.append((text, min(scores, default=0.0)))
        return results

    def _read_parts(self, parts: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        readings: list[tuple[str, float]] = []
        for start in range(0, len(parts), self.batch_size):
            pixels = np.stack(
                [
                    to_model_input(
                        part,
                        self.config.input_size,
                        self.config.mean,
                        self.config.std,
                        symmetric_padding=False,
                    )
                    for part in parts[start : start + self.batch_size]
                ]
            )
            logits = self._infer(pixels)
            readings.extend(decode_ctc(logits, self.config.vocab, self.config.blank_index))
        return readings

    def _infer(self, pixels: np.ndarray) -> np.ndarray:
        """Run the model. Training replaces this to score PyTorch models the same way."""
        return self._session.run(None, {"pixels": pixels})[0]


def extract_crop(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Cut out one (left, top, right, bottom) fractional box, using docTR's rounding."""
    height, width = image.shape[:2]
    left, top, right, bottom = np.round(box * [width, height, width, height]).astype(int)
    left, top = min(max(left, 0), width - 1), min(max(top, 0), height - 1)
    return image[top : max(bottom, top) + 1, left : max(right, left) + 1]


def decode_ctc(logits: np.ndarray, vocab: str, blank: int) -> list[tuple[str, float]]:
    """Decode (batch, time, classes) logits: merge repeats, then remove blanks.

    A character's confidence is its highest probability within its run. A word's
    confidence is its lowest character confidence, or 0 if there is no text.
    """
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    best_probability = (exponent / exponent.sum(axis=-1, keepdims=True)).max(axis=-1)
    best_class = logits.argmax(axis=-1)

    results = []
    for classes, scores in zip(best_class, best_probability, strict=True):
        starts = np.flatnonzero(np.r_[True, classes[1:] != classes[:-1]])
        labels = classes[starts]
        run_scores = np.maximum.reduceat(scores, starts)
        is_character = labels != blank
        text = "".join(vocab[label] for label in labels[is_character])
        results.append((text, float(run_scores[is_character].min()) if text else 0.0))
    return results


def split_wide_crop(crop: np.ndarray) -> tuple[list[np.ndarray], float]:
    """Split a very wide crop into overlapping parts.

    Returns the parts, and how much the last two overlap as a fraction of one part.
    """
    height, width = crop.shape[:2]
    if width / height <= MAX_ASPECT_RATIO:
        return [crop], 0.0
    part_width = math.ceil(height * PART_ASPECT_RATIO)
    step = part_width - math.floor(part_width * PART_OVERLAP)
    starts = list(range(0, width - part_width + 1, step))
    if starts[-1] + part_width < width:
        starts.append(width - part_width)
    last_overlap = (starts[-2] + part_width - starts[-1]) / part_width
    return [crop[:, start : start + part_width] for start in starts], last_overlap


def join_text(left: str, right: str, overlap: float) -> str:
    """Join text read from two overlapping parts.

    The characters beside the cut are dropped because they may be incomplete. The
    overlap length with the fewest differences is used, preferring lengths close to
    the expected one. The overlap is joined in the middle, as characters nearest the
    cut are the least reliable. This is a simpler version of docTR's approach.
    """
    if min(len(left), len(right)) <= 1:
        return left + right
    a, b = left[:-1], right[1:]
    expected = len(right) * overlap - 2

    # Start with no overlap, which costs more when more overlap is expected.
    best_cost, best_length = max(expected, 0.0) + 1.0, 0
    for length in range(1, min(len(a), len(b)) + 1):
        differences = sum(x != y for x, y in zip(a[-length:], b[:length], strict=True))
        if differences > 0.5 * length:
            continue
        cost = differences + abs(length - expected)
        if cost < best_cost:
            best_cost, best_length = cost, length

    if best_length == 0:
        # With almost no expected overlap, the characters at the cut are likely complete.
        return left + right if len(right) * overlap < 1 else a + b
    middle = best_length - best_length // 2
    return a[: len(a) - best_length + middle] + b[middle:]
