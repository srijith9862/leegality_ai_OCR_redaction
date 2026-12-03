"""Export the detector and recogniser to ONNX, with their runtime settings.

docTR's own export stops before the detector's final pooling and sigmoid. These are
included here, so the runtime receives the same text probability map as docTR.

Run from the project root:
    python -m training.export_onnx --recogniser-checkpoint checkpoints/C.pt
    python -m training.export_onnx --pretrained-recogniser    # A, not trained further

A recogniser must be chosen, so the included model cannot be replaced by accident.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import onnx
import torch
from doctr.models import crnn_mobilenet_v3_large, fast_base
from doctr.models.detection.fast.pytorch import reparameterize
from torch import nn

from training import ROOT

MODELS = ROOT / "models"
DETECTOR = "fast_base"
RECOGNISER = "crnn_mobilenet_v3_large"
OPSET = 18


class DetectorForExport(nn.Module):
    """Return docTR's final text probability map, not its raw output."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        logits = self.model(pixels)["logits"]
        return torch.sigmoid(self.model.pooling(logits))


class RecogniserForExport(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.model(pixels)["logits"]


def load_detector(*, reparameterised: bool) -> nn.Module:
    model = fast_base(pretrained=True).eval()
    if reparameterised:
        model = reparameterize(model).eval()
    model.exportable = True
    return model


def load_recogniser(checkpoint: Path | None = None) -> nn.Module:
    model = crnn_mobilenet_v3_large(pretrained=checkpoint is None, pretrained_backbone=False)
    if checkpoint is not None:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.eval()
    model.exportable = True
    return model


def export(model: nn.Module, example: torch.Tensor, path: Path, output_name: str) -> None:
    with torch.inference_mode():
        torch.onnx.export(
            model,
            (example,),
            str(path),
            input_names=["pixels"],
            output_names=[output_name],
            dynamic_axes={"pixels": {0: "batch"}, output_name: {0: "batch"}},
            opset_version=OPSET,
            dynamo=False,
        )
    onnx.checker.check_model(str(path))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    recogniser_choice = parser.add_mutually_exclusive_group(required=True)
    recogniser_choice.add_argument("--recogniser-checkpoint", type=Path)
    recogniser_choice.add_argument("--pretrained-recogniser", action="store_true")
    args = parser.parse_args()
    MODELS.mkdir(exist_ok=True)

    detector = load_detector(reparameterised=True)
    recogniser = load_recogniser(args.recogniser_checkpoint)
    det_path = MODELS / "detector.onnx"
    rec_path = MODELS / "recogniser.onnx"

    # Trace with a batch of 2, so a batch size of 1 is not fixed into the model.
    export(
        DetectorForExport(detector).eval(),
        torch.rand(2, *detector.cfg["input_shape"]),
        det_path,
        "probability",
    )
    export(
        RecogniserForExport(recogniser).eval(),
        torch.rand(2, *recogniser.cfg["input_shape"]),
        rec_path,
        "logits",
    )

    post = detector.postprocessor
    config = {
        "detector": {
            "architecture": DETECTOR,
            "file": det_path.name,
            "sha256": sha256(det_path),
            "input_size": list(detector.cfg["input_shape"][1:]),
            "mean": list(detector.cfg["mean"]),
            "std": list(detector.cfg["std"]),
            "keep_aspect_ratio": True,
            "symmetric_padding": True,
            "output": "probability after pooling and sigmoid",
            "binary_threshold": post.bin_thresh,
            "box_threshold": post.box_thresh,
            "unclip_ratio": post.unclip_ratio,
        },
        "recogniser": {
            "architecture": RECOGNISER,
            # verify_onnx and the ZIP builder look for this file in checkpoints/ and
            # check it against weights_sha256.
            "weights": (
                args.recogniser_checkpoint.name
                if args.recogniser_checkpoint
                else "docTR pretrained"
            ),
            "weights_sha256": (
                sha256(args.recogniser_checkpoint) if args.recogniser_checkpoint else None
            ),
            "file": rec_path.name,
            "sha256": sha256(rec_path),
            "input_size": list(recogniser.cfg["input_shape"][1:]),
            "mean": list(recogniser.cfg["mean"]),
            "std": list(recogniser.cfg["std"]),
            "keep_aspect_ratio": True,
            "symmetric_padding": False,
            "vocab": recogniser.cfg["vocab"],
            "ctc_blank_index": len(recogniser.cfg["vocab"]),
        },
        "opset": OPSET,
    }
    (MODELS / "config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    for path in (det_path, rec_path):
        print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
