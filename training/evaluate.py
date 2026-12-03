"""Score recognisers on word crops, using the engine's own image processing.

The engine code handles resizing, wide crops and decoding, so the scores match what
users get. The test sets need an explicit flag, and are only for the final run. An
existing test report is never replaced.

On validation data, the report also records the selection rule's decision and paired
differences from A (the same words, read by both models). Each model's predictions are
saved in the Git-ignored outputs folder, without labels, for later paired analyses.

Run from the project root:
    python -m training.evaluate                              # A, on validation data
    python -m training.evaluate --model B=checkpoints/B.pt   # also score B
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from textrecognizer.config import RecogniserConfig
from textrecognizer.recognition import CtcTextRecogniser
from training import ROOT
from training.data.crops import Crop, load_cord, load_iiit
from training.data.iiit5k import load_official
from training.export_onnx import load_recogniser
from training.metrics import (
    MIN_MEAN_GAIN,
    SelectionScores,
    alphanumeric,
    choose_model,
    is_allowed,
    normalise,
    recognition_metrics,
)

PREDICTIONS = ROOT / "outputs"


class TorchTextRecogniser(CtcTextRecogniser):
    """The engine's recogniser, but running a PyTorch model.

    The input size, normalisation and character set come from the model itself, so
    no exported ONNX model is needed.
    """

    def __init__(self, model: torch.nn.Module, batch_size: int = 64) -> None:
        cfg = model.cfg
        vocab = cfg["vocab"]
        config = RecogniserConfig(
            path=Path("PyTorch model"),  # not used: the model runs directly
            input_size=tuple(int(size) for size in cfg["input_shape"][1:]),
            mean=np.asarray(cfg["mean"], dtype=np.float32),
            std=np.asarray(cfg["std"], dtype=np.float32),
            vocab=vocab,
            blank_index=len(vocab),
        )
        self.model = model
        super().__init__(config, self._run_model, batch_size)

    def _run_model(self, pixels: np.ndarray) -> np.ndarray:
        exportable, training = self.model.exportable, self.model.training
        self.model.eval()
        self.model.exportable = True  # return logits only
        try:
            with torch.inference_mode():
                return self.model(torch.from_numpy(pixels))["logits"].numpy()
        finally:
            self.model.exportable = exportable
            self.model.train(training)


def predict(recogniser: CtcTextRecogniser, crops: Sequence[Crop]) -> list[str]:
    return [text for text, _ in recogniser.read([crop.image for crop in crops])]


def score(recogniser: CtcTextRecogniser, crops: Sequence[Crop]) -> dict:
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


def hits(crops: Sequence[Crop], predictions: Sequence[str], dataset: str) -> np.ndarray:
    """Words read correctly, scored as the selection rule scores each dataset."""
    if dataset.startswith("iiit5k"):  # ignoring case and punctuation
        same = [
            alphanumeric(normalise(crop.label)) == alphanumeric(normalise(text))
            for crop, text in zip(crops, predictions, strict=True)
        ]
    else:  # exact match
        same = [
            normalise(crop.label) == normalise(text)
            for crop, text in zip(crops, predictions, strict=True)
        ]
    return np.array(same)


def paired_difference(
    baseline: np.ndarray,
    candidate: np.ndarray,
    groups: Sequence[str],
    samples: int = 2000,
    seed: int = 0,
) -> dict:
    """The candidate's gain over the baseline on the same words, with a 95% interval.

    Whole groups (source images or pages) are resampled, as in ``grouped_interval``.
    """
    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for group, base, cand in zip(groups, baseline, candidate, strict=True):
        totals[group][0] += int(base)
        totals[group][1] += int(cand)
        totals[group][2] += 1
    table = np.array(list(totals.values()))
    chosen = np.random.default_rng(seed).integers(0, len(table), (samples, len(table)))
    picked = table[chosen]
    gains = (picked[..., 1].sum(axis=1) - picked[..., 0].sum(axis=1)) / picked[..., 2].sum(axis=1)
    return {
        "difference_points": round(100 * float(candidate.mean() - baseline.mean()), 2),
        "difference_95ci": [round(100 * float(v), 2) for v in np.percentile(gains, [2.5, 97.5])],
        "only_candidate_correct": int((candidate & ~baseline).sum()),
        "only_baseline_correct": int((baseline & ~candidate).sum()),
    }


def selection_record(models: dict[str, dict]) -> dict:
    """Apply the selection rule committed before training, and record its inputs."""
    scores = {
        name: SelectionScores.from_metrics(result["iiit5k"], result["cord"])
        for name, result in models.items()
    }
    baseline = scores.pop("A")
    return {
        "rule": (
            "documents may drop at most 0.5 points and amounts at most 1.0 point compared "
            "with A; the mean of IIIT-5K (ignoring case and punctuation) and documents "
            f"must beat A by at least {MIN_MEAN_GAIN} points"
        ),
        "minimum_mean": round(baseline.mean + MIN_MEAN_GAIN, 3),
        "means": {"A": round(baseline.mean, 3)}
        | {name: round(value.mean, 3) for name, value in scores.items()},
        "within_limits": {name: is_allowed(value, baseline) for name, value in scores.items()},
        "chosen": choose_model(baseline, scores),
    }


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
    output = args.output or ROOT / f"reports/recognition_{args.split}.json"
    if args.split == "test" and output.exists():
        parser.error(
            f"{output} already exists. The test sets are used once, so it is never "
            "replaced. Move it first only if a new final run is really intended."
        )

    checkpoints: dict[str, Path | None] = {"A": None}
    for item in args.model:
        name, separator, path = item.partition("=")
        if not separator or not name or name in checkpoints:
            parser.error(f"expected a unique NAME=CHECKPOINT, but got: {item}")
        checkpoints[name] = Path(path)

    sets = evaluation_sets(args.split)
    report: dict[str, object] = {"split": args.split, "models": {}}
    predictions: dict[str, dict[str, list[str]]] = {}
    for name, checkpoint in checkpoints.items():
        recogniser = TorchTextRecogniser(load_recogniser(checkpoint))
        predictions[name] = {dataset: predict(recogniser, crops) for dataset, crops in sets.items()}
        report["models"][name] = {  # type: ignore[index]
            "checkpoint": checkpoint.name if checkpoint else "docTR pretrained",
            **{
                dataset: recognition_metrics(
                    [crop.label for crop in crops],
                    predictions[name][dataset],
                    [crop.group for crop in crops],
                )
                for dataset, crops in sets.items()
            },
        }

    if args.split == "val" and len(checkpoints) > 1:
        report["selection"] = selection_record(report["models"])  # type: ignore[arg-type]
    if len(checkpoints) > 1:
        report["paired_differences_from_A"] = {
            name: {
                dataset: paired_difference(
                    hits(crops, predictions["A"][dataset], dataset),
                    hits(crops, predictions[name][dataset], dataset),
                    [crop.group for crop in crops],
                )
                for dataset, crops in sets.items()
            }
            for name in checkpoints
            if name != "A"
        }
        report["paired_differences_note"] = (
            "Gain over A in percentage points on the same words: IIIT-5K ignoring case and "
            "punctuation, CORD exact match. Intervals resample whole source images or pages."
        )

    PREDICTIONS.mkdir(exist_ok=True)
    (PREDICTIONS / f"predictions_{args.split}.json").write_text(
        json.dumps(
            {
                "split": args.split,
                "crops": {
                    dataset: [crop.name for crop in crops] for dataset, crops in sets.items()
                },
                "predictions": predictions,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    text = json.dumps(report, indent=2)
    output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
