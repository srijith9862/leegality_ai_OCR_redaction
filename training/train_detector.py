"""Side experiment: fine-tune the detector on IIIT-5K word crops alone.

Each training image is one IIIT-5K crop, prepared the way the engine prepares any image
for the detector: resized with its aspect ratio kept, then padded with black. Nothing
is pasted onto a page. The target is the word's box, the union of the dataset's
character boxes. The training split is used for training and the validation split for
choosing the weights. The test split is loaded only by ``check-crops --split test
--final-test``, once the detector is final.

The result is the detector of the ``iiit5k-both`` mode (see src/textrecognizer/modes.py).
Training writes checkpoints/detector_iiit5k.pt and reports/training_detector.json.

Run from the project root:
    python -m training.train_detector train --time-only 5
    python -m training.train_detector train
    python -m training.export_modes          # writes models/iiit5k_both/
    python -m training.train_detector check-crops
    python -m training.train_detector check-crops --split test --final-test
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from textrecognizer import OCREngine
from textrecognizer.detection import to_pixel_boxes
from textrecognizer.modes import mode_directory
from textrecognizer.preprocessing import input_layout, to_model_input
from training import ROOT
from training.data.crops import Crop, load_iiit
from training.data.iiit5k import RAW
from training.evaluate_pipeline import match_boxes
from training.export_onnx import load_detector

REPORTS = ROOT / "reports"
CHECKPOINT = ROOT / "checkpoints/detector_iiit5k.pt"
MODELS = mode_directory(ROOT / "models", "iiit5k-both")


@dataclass(frozen=True)
class DetectorTrainingConfig:
    input_size: int = 256  # training only; the exported model still takes 1024 x 1024
    batch_size: int = 8
    updates: int = 450  # at most 3,600 crops, about two passes over the training split
    warmup_updates: int = 25
    evaluate_every: int = 25
    patience: int = 4  # stop after this many checks without a lower validation loss
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    gradient_clip: float = 5.0
    seed: int = 20261203


def word_boxes(split: str = "train") -> dict[str, np.ndarray]:
    """Return each crop's word box as (top, left, bottom, right).

    ``split`` is the official split: "train" (which holds the validation crops too) or
    "test". The character boxes are (x, y, width, height) in pixels.
    """
    boxes = {}
    with (RAW / f"{split}CharBound.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            characters = np.array(
                [
                    [float(value) for value in line.strip(" []").split()]
                    for line in row["charBB"].strip("[]").split("\n")
                ]
            ).reshape(-1, 4)
            left, top = characters[:, 0].min(), characters[:, 1].min()
            right = (characters[:, 0] + characters[:, 2]).max()
            bottom = (characters[:, 1] + characters[:, 3]).max()
            boxes[row["ImgName"]] = np.array([top, left, bottom, right])
    return boxes


def clipped_box(crop: Crop, boxes: dict[str, np.ndarray]) -> np.ndarray:
    height, width = crop.image.shape[:2]
    top, left, bottom, right = boxes[crop.name]
    return np.array(
        [max(top, 0), max(left, 0), min(bottom, height), min(right, width)], dtype=float
    )


def model_target(crop: Crop, box: np.ndarray, size: int) -> np.ndarray:
    """Map a pixel box to fractions of the padded model input: (xmin, ymin, xmax, ymax)."""
    height, width = crop.image.shape[:2]
    top, left, new_height, new_width = input_layout(
        height, width, (size, size), symmetric_padding=True
    )
    box_top, box_left, box_bottom, box_right = box
    target = np.array(
        [
            (left + box_left * new_width / width) / size,
            (top + box_top * new_height / height) / size,
            (left + box_right * new_width / width) / size,
            (top + box_bottom * new_height / height) / size,
        ],
        dtype=np.float32,
    )
    return np.clip(target, 0, 1)[None]


def set_training_mode(model: nn.Module) -> None:
    """Train the weights, but keep the pretrained batch-norm statistics.

    Batches of 8 one-word crops are too small and too alike for new statistics.
    """
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def learning_rate_factor(update: int, config: DetectorTrainingConfig) -> float:
    if update < config.warmup_updates:
        return (update + 1) / config.warmup_updates
    remaining = max(config.updates - config.warmup_updates, 1)
    progress = min((update - config.warmup_updates) / remaining, 1)
    return 0.5 * (1 + math.cos(math.pi * progress))


def train(time_only: int | None, threads: int) -> None:
    config = DetectorTrainingConfig()
    torch.set_num_threads(threads)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    boxes = word_boxes()
    train_crops, val_crops = load_iiit("train"), load_iiit("val")
    model = load_detector(reparameterised=False)
    model.exportable = False
    class_name = model.class_names[0]
    mean = np.array(model.cfg["mean"], dtype=np.float32)
    std = np.array(model.cfg["std"], dtype=np.float32)
    size = config.input_size

    def batch_of(crops: list[Crop]) -> tuple[torch.Tensor, list[dict[str, np.ndarray]]]:
        pixels = np.stack(
            [
                to_model_input(crop.image, (size, size), mean, std, symmetric_padding=True)
                for crop in crops
            ]
        )
        targets = [
            {class_name: model_target(crop, clipped_box(crop, boxes), size)} for crop in crops
        ]
        return torch.from_numpy(pixels), targets

    def validation_loss() -> float:
        model.eval()
        losses = []
        with torch.inference_mode():
            for start in range(0, len(val_crops), 16):
                pixels, targets = batch_of(val_crops[start : start + 16])
                losses.append(float(model(pixels, target=targets)["loss"]) * len(targets))
        return sum(losses) / len(val_crops)

    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda update: learning_rate_factor(update, config)
    )
    order: list[int] = []

    def train_once() -> float:
        nonlocal order
        chosen = []
        for _ in range(config.batch_size):
            if not order:
                order = rng.permutation(len(train_crops)).tolist()
            chosen.append(train_crops[order.pop()])
        pixels, targets = batch_of(chosen)
        set_training_mode(model)
        loss = model(pixels, target=targets)["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError("training stopped: the loss is not a finite number")
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimiser.step()
        schedule.step()
        return float(loss.detach())

    if time_only:
        started = time.perf_counter()
        losses = [train_once() for _ in range(time_only)]
        seconds = (time.perf_counter() - started) / time_only
        print(
            f"{seconds:.2f} s per update, so about {seconds * config.updates / 60:.0f} min "
            f"for {config.updates} updates (evaluation not included)"
        )
        print("losses:", [round(loss, 3) for loss in losses])
        return

    CHECKPOINT.parent.mkdir(exist_ok=True)
    log: dict[str, object] = {
        "config": asdict(config),
        "threads": threads,
        "torch": torch.__version__,
        "crops": {"train": len(train_crops), "val": len(val_crops)},
        "pretrained_val_loss": round(validation_loss(), 4),
        "finished": False,
        "stopped_early": False,
        "history": [],
    }
    print("pretrained validation loss:", log["pretrained_val_loss"], flush=True)
    log_path = REPORTS / "training_detector.json"
    # Keep the weights with the lowest loss on held-out validation crops, and stop once
    # it has not improved for `patience` checks, so the model cannot keep fitting the
    # training crops after it stops getting better on unseen ones.
    best_loss = float(log["pretrained_val_loss"])  # type: ignore[arg-type]
    without_improvement = 0
    recent: list[float] = []
    started = time.perf_counter()
    for update in range(1, config.updates + 1):
        recent.append(train_once())
        if update % config.evaluate_every and update != config.updates:
            continue
        loss = validation_loss()
        improved = loss < best_loss
        entry = {
            "update": update,
            "mean_train_loss": round(float(np.mean(recent)), 4),
            "val_loss": round(loss, 4),
            "minutes": round((time.perf_counter() - started) / 60, 1),
        }
        recent = []
        log["history"].append(entry)  # type: ignore[attr-defined]
        if improved:
            best_loss, without_improvement = loss, 0
            torch.save(model.state_dict(), CHECKPOINT)
            log["best"] = entry
        else:
            without_improvement += 1
        log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(entry), "(best so far)" if improved else "", flush=True)
        if without_improvement >= config.patience:
            log["stopped_early"] = update < config.updates
            break

    if "best" not in log:
        raise RuntimeError("validation loss never fell below the pretrained detector's")
    log["finished"] = True
    log["updates_completed"] = update
    log["total_minutes"] = round((time.perf_counter() - started) / 60, 1)
    log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print("finished:", log["total_minutes"], "minutes", flush=True)


def crop_scores(found: list[int], predicted: list[int], ious: list[float]) -> dict[str, object]:
    total_found, total_predicted = sum(found), sum(predicted)
    return {
        "crops": len(found),
        "words_found_iou_0_5_percent": round(100 * total_found / len(found), 2),
        "boxes_predicted": total_predicted,
        "precision_percent": (
            round(100 * total_found / total_predicted, 2) if total_predicted else 0.0
        ),
        "mean_best_iou": round(float(np.mean(ious)), 3),
        "crops_with_no_box": sum(iou == 0.0 for iou in ious),
    }


def unseen_test_crops() -> set[str]:
    """Test crops whose filename prefix is not in the official training split."""
    with (ROOT / "reports/manifests/iiit5k_test.csv").open(encoding="utf-8") as handle:
        return {row["image"] for row in csv.DictReader(handle) if row["group_in_training"] == "0"}


def check_crops(split: str) -> None:
    """Score both detectors on IIIT-5K crops, at the engine's 1024 x 1024 input size."""
    output = REPORTS / f"detector_crops_{split}.json"
    if split == "test" and output.exists():
        raise SystemExit(
            f"{output} already exists. The test crops are used once, so it is never replaced."
        )
    boxes = word_boxes("test" if split == "test" else "train")
    crops = load_iiit(split)
    unseen = unseen_test_crops() if split == "test" else set()
    report: dict[str, object] = {"split": split}
    for name, folder in (("pretrained", ROOT / "models"), ("iiit5k_crops", MODELS)):
        detector = OCREngine.from_pretrained(folder).detector
        found: list[int] = []
        predicted: list[int] = []
        ious: list[float] = []
        for crop in crops:
            height, width = crop.image.shape[:2]
            label = clipped_box(crop, boxes)[None]
            pixel_boxes = to_pixel_boxes(detector.detect(crop.image).words, height, width)
            predicted.append(len(pixel_boxes))
            found.append(len(match_boxes(label, pixel_boxes)))
            if len(pixel_boxes):
                top_left = np.maximum(label[:, :2], pixel_boxes[:, :2])
                bottom_right = np.minimum(label[:, 2:], pixel_boxes[:, 2:])
                overlap = np.prod(np.clip(bottom_right - top_left, 0, None), axis=1)
                areas = np.prod(pixel_boxes[:, 2:] - pixel_boxes[:, :2], axis=1)
                union = np.prod(label[0, 2:] - label[0, :2]) + areas - overlap
                ious.append(float((overlap / union).max()))
            else:
                ious.append(0.0)
        scores = crop_scores(found, predicted, ious)
        if unseen:
            keep = [index for index, crop in enumerate(crops) if crop.name in unseen]
            scores["unseen_prefixes"] = crop_scores(
                [found[i] for i in keep], [predicted[i] for i in keep], [ious[i] for i in keep]
            )
        report[name] = scores
        print(name, json.dumps(scores), flush=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("train", "check-crops"))
    parser.add_argument("--time-only", type=int, metavar="UPDATES")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="confirm that the detector is final and the test crops may be used",
    )
    args = parser.parse_args()
    if args.split == "test" and not (args.step == "check-crops" and args.final_test):
        parser.error("the test crops are only for check-crops, with --final-test")
    if args.step == "train":
        train(args.time_only, args.threads)
    else:
        check_crops(args.split)


if __name__ == "__main__":
    main()
