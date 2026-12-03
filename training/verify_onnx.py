"""Check that the exported ONNX models match PyTorch on real validation data.

Only validation data is used. Exits with code 1 if a check fails.

Run from the project root:
    python -m training.verify_onnx

By default, the recogniser is compared with the checkpoint named in models/config.json,
which is C for the included models.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from doctr.models.preprocessor import PreProcessor
from PIL import Image

from training import ROOT
from training.data.cord import load_pages
from training.data.iiit5k import load_official, split_validation
from training.export_onnx import (
    MODELS,
    DetectorForExport,
    RecogniserForExport,
    load_detector,
    load_recogniser,
    sha256,
)

CHECKPOINTS = ROOT / "checkpoints"
PRETRAINED = "docTR pretrained"  # the name export_onnx records for A
MAX_BOX_SHIFT = 1.0  # pixels, at the detector's 1024 x 1024 input size
REDACTION_THRESHOLD = 0.05  # lower than docTR's default, as redaction will use


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def preprocess(model: torch.nn.Module, images: list[np.ndarray], symmetric: bool) -> torch.Tensor:
    processor = PreProcessor(
        tuple(model.cfg["input_shape"][1:]),
        batch_size=len(images),
        mean=model.cfg["mean"],
        std=model.cfg["std"],
        preserve_aspect_ratio=True,
        symmetric_pad=symmetric,
    )
    return torch.cat(processor(images))


def run_onnx(sess: ort.InferenceSession, pixels: torch.Tensor, batch: int) -> np.ndarray:
    parts = [
        sess.run(None, {"pixels": pixels[i : i + batch].numpy()})[0]
        for i in range(0, len(pixels), batch)
    ]
    return np.concatenate(parts)


def run_torch(model: torch.nn.Module, pixels: torch.Tensor, batch: int) -> np.ndarray:
    with torch.inference_mode():
        return torch.cat([model(part) for part in pixels.split(batch)]).numpy()


def largest_box_shift(reference: np.ndarray, other: np.ndarray, size: int) -> float | None:
    """Return the largest coordinate shift, or None if boxes cannot be matched."""
    if len(reference) != len(other):
        return None
    if len(reference) == 0:
        return 0.0
    # Match each box to the nearest one, so a change in contour order does not matter.
    a = reference[:, :4] * size
    b = other[:, :4] * size
    distance = np.abs(a[:, None] - b[None]).max(axis=2)
    nearest = distance.argmin(axis=1)
    if len(set(nearest.tolist())) != len(nearest):
        return None
    return float(distance[np.arange(len(a)), nearest].max())


def page_boxes(postprocessor, probability: np.ndarray) -> list[np.ndarray]:
    """Run docTR's full postprocessing on (N, 1, H, W) probability maps."""
    return [page[0] for page in postprocessor(probability.transpose(0, 2, 3, 1))]


def compare_detector(reference: np.ndarray, other: np.ndarray, postprocessor) -> dict:
    difference = np.abs(reference - other)
    result = {
        "max_abs_difference": float(difference.max()),
        "mean_abs_difference": float(difference.mean()),
    }
    for threshold in (postprocessor.bin_thresh, REDACTION_THRESHOLD):
        changed = (reference >= threshold) != (other >= threshold)
        result[f"pixels_changed_at_{threshold}"] = int(changed.sum())

    reference_boxes = page_boxes(postprocessor, reference)
    other_boxes = page_boxes(postprocessor, other)
    shifts = [
        largest_box_shift(a, b, reference.shape[-1])
        for a, b in zip(reference_boxes, other_boxes, strict=True)
    ]
    result["boxes"] = sum(map(len, reference_boxes))
    result["pages_with_unmatched_boxes"] = sum(shift is None for shift in shifts)
    result["max_box_shift_px"] = max((s for s in shifts if s is not None), default=0.0)
    result["passed"] = (
        result["boxes"] > 0
        and result["pages_with_unmatched_boxes"] == 0
        and result["max_box_shift_px"] <= MAX_BOX_SHIFT
    )
    return result


def check_detector(page_count: int) -> dict:
    images = [page.image for page in itertools.islice(load_pages("val"), page_count)]
    original = load_detector(reparameterised=False)
    fused = load_detector(reparameterised=True)
    post = original.postprocessor
    pixels = preprocess(original, images, symmetric=True)

    reference = run_torch(DetectorForExport(original).eval(), pixels, 1)
    comparisons = {
        "original_vs_reparameterised": compare_detector(
            reference, run_torch(DetectorForExport(fused).eval(), pixels, 1), post
        )
    }
    sess = session(MODELS / "detector.onnx")
    for batch in (1, 2, 3):
        comparisons[f"original_vs_onnx_batch_{batch}"] = compare_detector(
            reference, run_onnx(sess, pixels, batch), post
        )
    return {
        "validation_pages": len(images),
        "comparisons": comparisons,
        "passed": all(item["passed"] for item in comparisons.values()),
    }


def validation_crops(limit_per_dataset: int) -> list[np.ndarray]:
    _, val = split_validation(load_official("train"))
    iiit: list[np.ndarray] = []
    for sample in val[:limit_per_dataset]:
        with Image.open(sample.path) as image:
            iiit.append(np.asarray(image.convert("RGB")))

    cord: list[np.ndarray] = []
    for page in load_pages("val"):
        height, width = page.image.shape[:2]
        for word in page.words:
            top, left, bottom, right = word.box
            crop = page.image[max(top, 0) : min(bottom, height), max(left, 0) : min(right, width)]
            if crop.size:
                cord.append(crop.copy())
        if len(cord) >= limit_per_dataset:
            break
    return iiit + cord[:limit_per_dataset]


def check_recogniser(limit: int, checkpoint: Path | None) -> dict:
    model = load_recogniser(checkpoint)
    crops = validation_crops(limit)
    pixels = preprocess(model, crops, symmetric=False)

    def decode(logits: np.ndarray) -> list[str]:
        return [word for word, _ in model.postprocessor(torch.from_numpy(logits))]

    reference = run_torch(RecogniserForExport(model).eval(), pixels, 64)
    reference_text = decode(reference)
    sess = session(MODELS / "recogniser.onnx")
    batches = {}
    for batch in (1, 7, 64):
        output = run_onnx(sess, pixels, batch)
        batches[str(batch)] = {
            "max_abs_logit_difference": float(np.abs(reference - output).max()),
            "different_text": sum(
                a != b for a, b in zip(reference_text, decode(output), strict=True)
            ),
        }
    non_empty = sum(bool(text) for text in reference_text)
    return {
        "validation_crops": len(crops),
        "non_empty_predictions": non_empty,
        "batches": batches,
        "passed": non_empty > 0 and all(b["different_text"] == 0 for b in batches.values()),
    }


def check_config() -> dict:
    """Check that config.json matches the model files being tested."""
    config = json.loads((MODELS / "config.json").read_text(encoding="utf-8"))
    matches = {
        part: sha256(MODELS / config[part]["file"]) == config[part]["sha256"]
        for part in ("detector", "recogniser")
    }
    return {"checksums_match": matches, "passed": all(matches.values())}


def configured_checkpoint(config_path: Path = MODELS / "config.json") -> Path | None:
    """Return the checkpoint that the recogniser in ``models/`` was exported from.

    ``export_onnx`` records the checkpoint's file name and checksum. None means the
    pretrained model (A). Raises ValueError if the file in ``checkpoints/`` is missing
    or is not the one that was exported.
    """
    recogniser = json.loads(config_path.read_text(encoding="utf-8"))["recogniser"]
    if recogniser["weights"] == PRETRAINED:
        return None
    path = CHECKPOINTS / recogniser["weights"]
    if not path.is_file():
        raise ValueError(f"checkpoint not found: {path}")
    expected = recogniser.get("weights_sha256")
    if expected and sha256(path) != expected:
        raise ValueError(f"{path} is not the checkpoint the included model was exported from")
    return path


def choose_checkpoint(
    checkpoint: Path | None,
    pretrained: bool,
    config_path: Path = MODELS / "config.json",
) -> tuple[Path | None, str | None]:
    """Pick the PyTorch weights to compare with, and say if they differ from the export.

    Returns the checkpoint (None for the pretrained model) and an optional note.
    """
    configured = configured_checkpoint(config_path)
    if pretrained:
        chosen = None
    elif checkpoint is not None:
        if not checkpoint.is_file():
            raise ValueError(f"checkpoint not found: {checkpoint}")
        chosen = checkpoint
    else:
        return configured, None
    same = (chosen is None and configured is None) or (
        chosen is not None and configured is not None and sha256(chosen) == sha256(configured)
    )
    note = (
        None
        if same
        else (
            "these weights are not the ones models/recogniser.onnx was exported from, "
            "so the recogniser check is expected to fail"
        )
    )
    return chosen, note


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages", type=int, default=12)
    parser.add_argument("--crops-per-dataset", type=int, default=200)
    recogniser_choice = parser.add_mutually_exclusive_group()
    recogniser_choice.add_argument(
        "--recogniser-checkpoint",
        type=Path,
        help="default: the checkpoint named in models/config.json",
    )
    recogniser_choice.add_argument("--pretrained-recogniser", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/onnx_parity.json")
    args = parser.parse_args()
    try:
        checkpoint, note = choose_checkpoint(args.recogniser_checkpoint, args.pretrained_recogniser)
    except ValueError as error:
        parser.error(str(error))
    if note:
        print(f"note: {note}", file=sys.stderr)

    report = {
        "versions": {
            "torch": torch.__version__,
            "onnxruntime": ort.__version__,
            "opencv": cv2.__version__,
        },
        "recogniser_weights": checkpoint.name if checkpoint else PRETRAINED,
        "max_box_shift_allowed_px": MAX_BOX_SHIFT,
        "config": check_config(),
        "detector": check_detector(args.pages),
        "recogniser": check_recogniser(args.crops_per_dataset, checkpoint),
    }
    report["passed"] = all(report[key]["passed"] for key in ("config", "detector", "recogniser"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
