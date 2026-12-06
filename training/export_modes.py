"""Export the models for the two IIIT-5K-only modes, next to the included models.

* ``iiit5k-recogniser``: the pretrained detector with recogniser B (IIIT-5K only).
  Written to models/iiit5k_recogniser/. It shares models/detector.onnx.
* ``iiit5k-both``: the detector trained on IIIT-5K crops (``training/train_detector.py``)
  with recogniser B. Written to models/iiit5k_both/. It shares the recogniser above.

Each folder has its own config.json, so it can also be used with ``--models``.

Run from the project root, after training B and the detector:
    python -m training.export_modes
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from doctr.models.detection.fast.pytorch import reparameterize

from textrecognizer.modes import mode_directory
from training import ROOT
from training.export_onnx import (
    MODELS,
    DetectorForExport,
    RecogniserForExport,
    export,
    load_detector,
    load_recogniser,
    sha256,
)

RECOGNISER_B = ROOT / "checkpoints/B.pt"
DETECTOR_IIIT5K = ROOT / "checkpoints/detector_iiit5k.pt"


def write_config(folder: Path, config: dict) -> None:
    (folder / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    base = json.loads((MODELS / "config.json").read_text(encoding="utf-8"))
    recogniser_folder = mode_directory(MODELS, "iiit5k-recogniser")
    both_folder = mode_directory(MODELS, "iiit5k-both")
    for folder in (recogniser_folder, both_folder):
        folder.mkdir(parents=True, exist_ok=True)

    recogniser = load_recogniser(RECOGNISER_B)
    recogniser_path = recogniser_folder / "recogniser.onnx"
    export(
        RecogniserForExport(recogniser).eval(),
        torch.rand(2, *recogniser.cfg["input_shape"]),
        recogniser_path,
        "logits",
    )
    recogniser_section = {
        **base["recogniser"],
        "weights": RECOGNISER_B.name,
        "weights_sha256": sha256(RECOGNISER_B),
        "file": recogniser_path.name,
        "sha256": sha256(recogniser_path),
    }
    write_config(
        recogniser_folder,
        {
            **base,
            "detector": {**base["detector"], "file": "../" + base["detector"]["file"]},
            "recogniser": recogniser_section,
        },
    )

    detector = load_detector(reparameterised=False)
    detector.load_state_dict(torch.load(DETECTOR_IIIT5K, map_location="cpu", weights_only=True))
    detector = reparameterize(detector.eval()).eval()
    detector.exportable = True
    detector_path = both_folder / "detector.onnx"
    export(
        DetectorForExport(detector).eval(),
        torch.rand(2, *detector.cfg["input_shape"]),
        detector_path,
        "probability",
    )
    write_config(
        both_folder,
        {
            **base,
            "detector": {
                **base["detector"],
                "weights": DETECTOR_IIIT5K.name,
                "weights_sha256": sha256(DETECTOR_IIIT5K),
                "file": detector_path.name,
                "sha256": sha256(detector_path),
            },
            "recogniser": {
                **recogniser_section,
                "file": f"../{recogniser_folder.name}/{recogniser_path.name}",
            },
        },
    )
    for path in (recogniser_path, detector_path):
        print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
