"""Score recognisers on word crops, using the engine's own image processing.

The engine code handles resizing, wide crops and decoding, so the scores match what
users get. The test sets need an explicit flag, and are only for the final Day 5 run.

Run from the project root:
    python -m training.evaluate                              # A, on validation data
    python -m training.evaluate --model B=checkpoints/B.pt   # also score B
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from textrecognizer.config import load_model_config
from textrecognizer.recognition import OnnxTextRecogniser
from training.data.crops import Crop, load_cord, load_iiit
from training.data.iiit5k import load_official
from training.export_onnx import MODELS, load_recogniser
from training.metrics import recognition_metrics


class TorchTextRecogniser(OnnxTextRecogniser):
    """The engine's recogniser, but running a PyTorch model."""

    def __init__(self, model: torch.nn.Module, batch_size: int = 64) -> None:
        _, config = load_model_config(MODELS)
        vocab = model.cfg["vocab"]
        self.config = replace(config, vocab=vocab, blank_index=len(vocab))
        self.batch_size = batch_size
        self.model = model

    def _infer(self, pixels: np.ndarray) -> np.ndarray:
        exportable, training = self.model.exportable, self.model.training
        self.model.eval()
        self.model.exportable = True  # return logits only
        try:
            with torch.inference_mode():
                return self.model(torch.from_numpy(pixels))["logits"].numpy()
        finally:
            self.model.exportable = exportable
            self.model.train(training)


def predict(recogniser: OnnxTextRecogniser, crops: Sequence[Crop]) -> list[str]:
    return [text for text, _ in recogniser.read([crop.image for crop in crops])]


def score(recogniser: OnnxTextRecogniser, crops: Sequence[Crop]) -> dict:
    return recognition_metrics(
        [crop.label for crop in crops],
        predict(recogniser, crops),
        [crop.group for crop in crops],
    )


def evaluation_sets(split: str) -> dict[str, list[Crop]]:
    iiit = load_iiit(split)
    sets = {"iiit5k": iiit, "cord": load_cord(split)}
    if split == "test":
        # Many official test crops seem to share a source image with training crops.
        seen = {sample.group for sample in load_official("train")}
        sets["iiit5k_unseen_prefix"] = [crop for crop in iiit if crop.group not in seen]
    return sets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="NAME=CHECKPOINT",
        help="another model to score (can be used more than once)",
    )
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="confirm that the system is frozen and the test sets may be used",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.split == "test" and not args.final_test:
        parser.error("the test sets are for the final run only; add --final-test to use them")

    checkpoints: dict[str, Path | None] = {"A": None}
    for item in args.model:
        name, separator, path = item.partition("=")
        if not separator or not name or name in checkpoints:
            parser.error(f"expected a unique NAME=CHECKPOINT, but got: {item}")
        checkpoints[name] = Path(path)

    sets = evaluation_sets(args.split)
    report: dict[str, object] = {"split": args.split, "models": {}}
    for name, checkpoint in checkpoints.items():
        recogniser = TorchTextRecogniser(load_recogniser(checkpoint))
        report["models"][name] = {  # type: ignore[index]
            "checkpoint": checkpoint.name if checkpoint else "docTR pretrained",
            **{dataset: score(recogniser, crops) for dataset, crops in sets.items()},
        }
    output = args.output or Path(f"reports/recognition_{args.split}.json")
    text = json.dumps(report, indent=2)
    output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
