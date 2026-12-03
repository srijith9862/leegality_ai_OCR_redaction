"""Read the text in word crops."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np

from .config import RecogniserConfig
from .preprocessing import to_model_input
from .runtime import RuntimeOptions, check_model_shapes, create_session

# These match docTR. Very wide crops would be squashed too much at 32 x 128, so they
# are read in overlapping parts and then joined.
MAX_ASPECT_RATIO = 8
PART_ASPECT_RATIO = 6
PART_OVERLAP = 0.5
# Two parts reading the same character this close together (as a fraction of the usual
# character spacing) are treated as one character. Chosen on synthetic long numbers.
DUPLICATE_DISTANCE = 0.5


class TextRecogniser(Protocol):
    """The only recognition interface used by the rest of the engine."""

    def read(self, crops: Sequence[np.ndarray]) -> list[tuple[str, float]]: ...


Infer = Callable[[np.ndarray], np.ndarray]


class CtcTextRecogniser:
    """Read word crops with any CTC model, given as a function.

    ``infer`` takes a (batch, 3, height, width) float32 array, prepared as described by
    ``config``, and returns (batch, time, classes) logits. The engine uses ONNX Runtime;
    training passes a PyTorch model, so both are scored with the same image processing,
    splitting, joining and decoding.
    """

    def __init__(self, config: RecogniserConfig, infer: Infer, batch_size: int = 64) -> None:
        self.config = config
        self.infer = infer
        self.batch_size = batch_size

    def read(self, crops: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        """Return the text and confidence for each crop, in the same order."""
        parts: list[np.ndarray] = []
        layout: list[tuple[int, list[int], int]] = []  # first part, part starts, part width
        for crop in crops:
            starts, part_width = part_starts(*crop.shape[:2])
            layout.append((len(parts), starts, part_width))
            parts.extend(crop[:, start : start + part_width] for start in starts)
        readings = self._read_parts(parts)

        results = []
        for first, starts, part_width in layout:
            group = readings[first : first + len(starts)]
            if len(group) == 1:
                results.append((group[0][0], group[0][1]))
                continue
            text = join_by_position(
                [(reading[0], reading[2]) for reading in group], starts, part_width
            )
            scores = [score for part, score, _ in group if part]
            results.append((text, min(scores, default=0.0)))
        return results

    def _read_parts(self, parts: Sequence[np.ndarray]) -> list[tuple[str, float, list[float]]]:
        readings: list[tuple[str, float, list[float]]] = []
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
            logits = self.infer(pixels)
            readings.extend(
                decode_ctc_with_positions(logits, self.config.vocab, self.config.blank_index)
            )
        return readings


class OnnxTextRecogniser(CtcTextRecogniser):
    """Run the CRNN in ONNX Runtime and decode its output with greedy CTC."""

    def __init__(
        self,
        config: RecogniserConfig,
        batch_size: int = 64,
        runtime: RuntimeOptions | None = None,
    ) -> None:
        session = create_session(config.path, config.sha256, runtime)
        check_model_shapes(session, config.path.name, config.input_size, config.blank_index + 1)

        def infer(pixels: np.ndarray) -> np.ndarray:
            return session.run(None, {"pixels": pixels})[0]

        super().__init__(config, infer, batch_size)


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
    return [(text, score) for text, score, _ in decode_ctc_with_positions(logits, vocab, blank)]


def decode_ctc_with_positions(
    logits: np.ndarray, vocab: str, blank: int
) -> list[tuple[str, float, list[float]]]:
    """Like ``decode_ctc``, and also return where each character is.

    A position is the centre of the character's run of time steps, as a fraction of the
    input's width (0 = left edge, 1 = right edge).
    """
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exponent = np.exp(shifted)
    best_probability = (exponent / exponent.sum(axis=-1, keepdims=True)).max(axis=-1)
    best_class = logits.argmax(axis=-1)
    steps = logits.shape[1]

    results = []
    for classes, scores in zip(best_class, best_probability, strict=True):
        starts = np.flatnonzero(np.r_[True, classes[1:] != classes[:-1]])
        ends = np.r_[starts[1:], steps]
        labels = classes[starts]
        run_scores = np.maximum.reduceat(scores, starts)
        is_character = labels != blank
        text = "".join(vocab[label] for label in labels[is_character])
        positions = ((starts + ends) / 2 / steps)[is_character].tolist()
        score = float(run_scores[is_character].min()) if text else 0.0
        results.append((text, score, positions))
    return results


def split_wide_crop(crop: np.ndarray) -> tuple[list[np.ndarray], float]:
    """Split a very wide crop into overlapping parts.

    Returns the parts, and how much the last two overlap as a fraction of one part.
    """
    starts, part_width = part_starts(*crop.shape[:2])
    if len(starts) == 1:
        return [crop], 0.0
    last_overlap = (starts[-2] + part_width - starts[-1]) / part_width
    return [crop[:, start : start + part_width] for start in starts], last_overlap


def part_starts(height: int, width: int) -> tuple[list[int], int]:
    """Where each part of a crop starts, and the part width.

    A crop up to 8 times wider than it is tall is read in one part. A wider crop is read
    in overlapping parts, 6 times wider than tall, so each part keeps the model's shape.
    """
    if width / height <= MAX_ASPECT_RATIO:
        return [0], width
    part_width = math.ceil(height * PART_ASPECT_RATIO)
    step = part_width - math.floor(part_width * PART_OVERLAP)
    starts = list(range(0, width - part_width + 1, step))
    if starts[-1] + part_width < width:
        starts.append(width - part_width)
    return starts, part_width


def join_by_position(
    readings: Sequence[tuple[str, Sequence[float]]], starts: Sequence[int], part_width: int
) -> str:
    """Join text read from overlapping parts, using where each character was read.

    Each part keeps the characters before the middle of its overlap with the next part,
    and the next part supplies the rest. A character read by both parts, just either
    side of the cut, is kept once. Matching the text instead cannot tell how many
    characters of a run such as "1111" are shared, so it can add or drop one.
    """
    found: list[tuple[float, str, int]] = []  # position in the crop, character, part
    for index, (text, positions) in enumerate(readings):
        low = -math.inf if index == 0 else (starts[index - 1] + part_width + starts[index]) / 2
        last = index == len(readings) - 1
        high = math.inf if last else (starts[index] + part_width + starts[index + 1]) / 2
        for character, position in zip(text, positions, strict=True):
            x = starts[index] + position * part_width
            if low <= x < high:
                found.append((x, character, index))
    if len(found) < 2:
        return "".join(character for _, character, _ in found)

    # The same character read by both parts lands close to the cut on either side.
    gaps = [b[0] - a[0] for a, b in itertools.pairwise(found) if a[2] == b[2]]
    spacing = float(np.median(gaps)) if gaps else part_width / 10
    kept = [found[0]]
    for current in found[1:]:
        previous = kept[-1]
        duplicate = (
            current[2] != previous[2]
            and current[1] == previous[1]
            and current[0] - previous[0] < DUPLICATE_DISTANCE * spacing
        )
        if not duplicate:
            kept.append(current)
    return "".join(character for _, character, _ in kept)
