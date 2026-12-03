"""Word crops for training and evaluation, the IIIT-5K label filter and augmentation."""

from __future__ import annotations

import csv
import itertools
from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from textrecognizer.recognition import MAX_ASPECT_RATIO
from training import ROOT
from training.data.cord import load_pages
from training.data.iiit5k import Sample, load_official, split_validation
from training.metrics import normalise

FILTER_FILE = ROOT / "reports/manifests/iiit5k_filtered_out.csv"
CROP_MARGIN = 0.15  # extra CORD image around training crops, for moving the edges


@dataclass(frozen=True)
class Crop:
    name: str
    group: str  # source image (IIIT-5K) or page (CORD)
    label: str
    image: np.ndarray  # RGB
    margin: tuple[int, int, int, int] = (0, 0, 0, 0)  # extra top, left, bottom, right


def _iiit_samples(split: str) -> list[Sample]:
    if split == "test":
        return load_official("test")
    train, val = split_validation(load_official("train"))
    return {"train": train, "val": val}[split]


def load_iiit(split: str) -> list[Crop]:
    crops = []
    for sample in _iiit_samples(split):
        with Image.open(sample.path) as image:
            pixels = np.array(image.convert("RGB"))
        crops.append(Crop(sample.name, sample.group, sample.label, pixels))
    return crops


def load_cord(split: str, *, with_margin: bool = False) -> list[Crop]:
    """Cut out labelled words. Boxes that go past the image edge are clipped."""
    crops = []
    for page in load_pages(split):
        height, width = page.image.shape[:2]
        for index, word in enumerate(page.words):
            top, left, bottom, right = word.box
            top, left = max(top, 0), max(left, 0)
            bottom, right = min(bottom, height), min(right, width)
            if bottom <= top or right <= left:
                continue
            extra = round((bottom - top) * CROP_MARGIN) if with_margin else 0
            outer = (
                max(top - extra, 0),
                max(left - extra, 0),
                min(bottom + extra, height),
                min(right + extra, width),
            )
            crops.append(
                Crop(
                    f"{page.page_id}#{index}",
                    page.page_id,
                    word.text,
                    page.image[outer[0] : outer[2], outer[1] : outer[3]].copy(),
                    (top - outer[0], left - outer[1], outer[2] - bottom, outer[3] - right),
                )
            )
    return crops


def is_trainable(crop: Crop, vocab: str, time_steps: int) -> bool:
    """Check that CTC can learn the label and the engine would not split the crop."""
    label = normalise(crop.label)
    repeats = sum(a == b for a, b in itertools.pairwise(label))
    top, left, bottom, right = crop.margin
    height = crop.image.shape[0] - top - bottom
    width = crop.image.shape[1] - left - right
    return (
        0 < len(label) <= time_steps - repeats  # repeated characters need a blank between
        and all(character in vocab for character in label)
        and width / height <= MAX_ASPECT_RATIO
    )


def has_punctuation(text: str) -> bool:
    return any(not character.isalnum() for character in normalise(text))


def filter_iiit(
    crops: Sequence[Crop], predictions: Sequence[str], *, save: bool = True
) -> list[Crop]:
    """Leave out IIIT-5K crops where the pretrained model sees punctuation.

    IIIT-5K labels never include punctuation, even when it is clearly visible. No
    labels are changed. The filter misses some bad labels and may drop good ones.
    If ``save`` is true, the names of the removed crops are saved, but not their labels.
    """
    kept, removed = [], []
    for crop, prediction in zip(crops, predictions, strict=True):
        (removed if has_punctuation(prediction) else kept).append(crop)
    if not save:
        return kept
    FILTER_FILE.parent.mkdir(parents=True, exist_ok=True)
    with FILTER_FILE.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["image"])
        writer.writerows([crop.name] for crop in removed)
    return kept


def augment(crop: Crop, rng: np.random.Generator, *, add_lines: bool) -> np.ndarray:
    """Make a random training version of a crop. Never use this for evaluation."""
    image = _move_edges(crop, rng)
    if rng.random() < 0.3:
        image = _rotate(image, rng.uniform(-3, 3))
    if add_lines and rng.random() < 0.15:
        image = _draw_line(image, rng)
    if rng.random() < 0.5:
        contrast, brightness = rng.uniform(0.6, 1.3), rng.uniform(-30, 30)
        middle = image.mean()
        adjusted = (image.astype(np.float32) - middle) * contrast + middle + brightness
        image = np.clip(adjusted, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        # Blur by text height, so small and large crops are affected equally.
        image = cv2.GaussianBlur(image, (0, 0), max(image.shape[0] / 32 * rng.uniform(0.3, 1), 0.1))
    if rng.random() < 0.25:
        noise = rng.normal(0, rng.uniform(2, 12), image.shape)
        image = np.clip(image + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        quality = int(rng.integers(30, 90))
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image


def _move_edges(crop: Crop, rng: np.random.Generator) -> np.ndarray:
    """Vary how much margin is kept, because detected boxes are not exact.

    The crop only moves outward from the labelled box, so characters are not cut off.
    """
    height, width = crop.image.shape[:2]
    top, left, bottom, right = (int(rng.integers(0, extra + 1)) for extra in crop.margin)
    return crop.image[top : height - bottom, left : width - right]


def _rotate(image: np.ndarray, degrees: float) -> np.ndarray:
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1)
    return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)


def _draw_line(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw a table-like line near the top, bottom or one side of the crop."""
    image = image.copy()
    height, width = image.shape[:2]
    thickness = max(1, round(height * rng.uniform(0.03, 0.08)))
    shade = int(rng.integers(0, 110))
    colour = (shade, shade, shade)
    if rng.random() < 0.7:
        offset = round(height * rng.uniform(0, 0.12))
        y = offset if rng.random() < 0.5 else height - 1 - offset
        cv2.line(image, (0, y), (width - 1, y), colour, thickness)
    else:
        # Keep this close to the edge, so it does not look like an extra "1" or "l".
        x = 0 if rng.random() < 0.5 else width - 1
        cv2.line(image, (x, 0), (x, height - 1), colour, thickness)
    return image
