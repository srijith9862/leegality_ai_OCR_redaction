"""Named sets of models. Each mode is a folder with its own config.json.

* ``default``: the pretrained detector with recogniser C, fine-tuned on IIIT-5K and
  CORD. It had the best validation results, so it is used unless another is chosen.
* ``iiit5k-recogniser``: the pretrained detector with recogniser B, fine-tuned on
  IIIT-5K only.
* ``iiit5k-both``: a detector and recogniser B, both fine-tuned on IIIT-5K only.
"""

from __future__ import annotations

from pathlib import Path

from .types import ModelError

DEFAULT_MODE = "default"
MODES = {
    DEFAULT_MODE: ".",
    "iiit5k-recogniser": "iiit5k_recogniser",
    "iiit5k-both": "iiit5k_both",
}


def mode_directory(models: Path, mode: str) -> Path:
    """Return the folder that holds a mode's config.json, inside the models folder."""
    try:
        return models / MODES[mode]
    except KeyError:
        names = ", ".join(MODES)
        raise ModelError(f"unknown mode {mode!r}; choose one of: {names}") from None
