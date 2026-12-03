"""Model settings from ``config.json``, and engine settings chosen by the caller."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .preprocessing import Step
from .runtime import RuntimeOptions
from .types import ModelError


@dataclass(frozen=True)
class DetectorConfig:
    path: Path
    input_size: tuple[int, int]
    mean: np.ndarray
    std: np.ndarray
    binary_threshold: float
    box_threshold: float
    unclip_ratio: float
    sha256: str | None = None  # checked again on the bytes that are loaded


@dataclass(frozen=True)
class RecogniserConfig:
    path: Path
    input_size: tuple[int, int]
    mean: np.ndarray
    std: np.ndarray
    vocab: str
    blank_index: int
    sha256: str | None = None  # checked again on the bytes that are loaded


@dataclass(frozen=True)
class RedactionSettings:
    """Defaults chosen on CORD validation pages.

    See ``reports/redaction_tuning.json`` and ``reports/redaction_comparison.json``.
    Lowering the detection threshold made almost no difference. Larger margins helped
    most. The rotated and padded views found more missed text, but take extra time. Tiles
    and extra views during repeat checks helped too little for the time they added.
    """

    threshold: float = 0.05
    expand_ratio: float = 0.30  # of the box's shorter side, added to every side
    min_expand: int = 2  # pixels
    inpaint_radius: int = 3
    extra_passes: int = 2
    # Extra checks for text the normal check may miss: "rotated", "padded" or "tiles".
    # They run once before redaction, so each one adds to the processing time.
    views: tuple[str, ...] = ("rotated", "padded")
    # Also use the extra checks in every repeat check. This is slower.
    recheck_with_views: bool = False
    # Pages longer than this (in pixels) are also checked in tiles, before redaction and
    # in every repeat check: the detector sees the whole page at 1024 x 1024, so small or
    # thin text on a large page can be missed. This costs extra detector runs on large
    # pages. A rule based on the size of the text found was tried, but it missed thin
    # digits that tiles do find. None turns this off.
    tiles_above: int | None = 2048
    # Images whose longer side is shorter than this skip the extra views: they cannot
    # hold text that the normal check would miss, and each view costs a detector run.
    views_min_size: int = 32
    # A margin is based on a box's shorter side, but at most this many times the
    # page's median shorter side. Boxes that join a block of text would otherwise get
    # very large margins. None turns this off.
    margin_cap: float | None = 3.0

    def __post_init__(self) -> None:
        unknown = set(self.views) - {"rotated", "padded", "tiles"}
        if unknown:
            raise ValueError(f"unknown redaction views: {sorted(unknown)}")
        if not 0 < self.threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        if self.expand_ratio < 0 or self.min_expand < 0 or self.extra_passes < 0:
            raise ValueError("expansion and extra passes cannot be negative")
        if self.inpaint_radius < 1:
            raise ValueError("inpaint radius must be at least 1")
        if self.margin_cap is not None and self.margin_cap <= 0:
            raise ValueError("the margin cap must be positive")


@dataclass(frozen=True)
class EngineSettings:
    preprocessing: tuple[Step, ...] = ()  # optional steps are off by default
    redaction: RedactionSettings = field(default_factory=RedactionSettings)
    recognition_batch_size: int = 64
    # Threads, idle spinning, memory arena and execution providers for ONNX Runtime.
    runtime: RuntimeOptions = field(default_factory=RuntimeOptions)

    def __post_init__(self) -> None:
        if self.recognition_batch_size < 1:
            raise ValueError("recognition batch size must be at least 1")


def load_model_config(directory: Path) -> tuple[DetectorConfig, RecogniserConfig]:
    """Read the settings and check that each model file exists.

    Each file's checksum is checked when the model is loaded, on the same bytes
    (see ``runtime.create_session``), so the file is read only once.
    """
    path = directory / "config.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        det, rec = raw["detector"], raw["recogniser"]
        detector = DetectorConfig(
            path=_checked_file(directory, det),
            input_size=_size(det),
            mean=np.asarray(det["mean"], dtype=np.float32),
            std=np.asarray(det["std"], dtype=np.float32),
            binary_threshold=float(det["binary_threshold"]),
            box_threshold=float(det["box_threshold"]),
            unclip_ratio=float(det["unclip_ratio"]),
            sha256=det["sha256"],
        )
        recogniser = RecogniserConfig(
            path=_checked_file(directory, rec),
            input_size=_size(rec),
            mean=np.asarray(rec["mean"], dtype=np.float32),
            std=np.asarray(rec["std"], dtype=np.float32),
            vocab=rec["vocab"],
            blank_index=int(rec["ctc_blank_index"]),
            sha256=rec["sha256"],
        )
    except FileNotFoundError as error:
        raise ModelError(f"model file not found: {error.filename}") from error
    except OSError as error:
        # Errors while reading an open file may not say which file it was.
        source = f"model file {error.filename}" if error.filename else f"the models in {directory}"
        raise ModelError(f"could not read {source}: {error.strerror or error}") from error
    except (KeyError, TypeError, ValueError) as error:
        raise ModelError(f"invalid model settings in {path.name}: {error}") from error
    if recogniser.blank_index != len(recogniser.vocab):
        raise ModelError("the CTC blank index must come directly after the character set")
    return detector, recogniser


def _size(section: dict) -> tuple[int, int]:
    height, width = section["input_size"]
    return int(height), int(width)


def _checked_file(directory: Path, section: dict) -> Path:
    path = directory / section["file"]
    if not path.is_file():
        raise FileNotFoundError(2, "No such file", str(path))
    if not isinstance(section["sha256"], str) or len(section["sha256"]) != 64:
        raise ValueError(f"{path.name} needs a SHA-256 checksum in config.json")
    return path
