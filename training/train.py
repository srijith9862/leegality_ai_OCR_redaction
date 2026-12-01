"""Fine-tune the pretrained CRNN.

Run B: IIIT-5K training crops, with their labels unchanged.
Run C: filtered IIIT-5K crops (25% of each batch) plus CORD training crops (75%).

Both use the same settings and number of updates. The best checkpoint is chosen on
validation data with the rule in ``training/metrics.py``. Test data is never loaded.

Run from the project root:
    python -m training.train B
    python -m training.train C
    python -m training.train C --time-only 20     # time 20 updates, save no model
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from textrecognizer.preprocessing import to_model_input
from training.data.crops import (
    Crop,
    augment,
    filter_iiit,
    is_trainable,
    load_cord,
    load_iiit,
)
from training.evaluate import TorchTextRecogniser, predict, score
from training.export_onnx import load_recogniser
from training.metrics import SelectionScores, is_allowed, normalise

CHECKPOINTS = Path("checkpoints")
REPORTS = Path("reports")
TIME_STEPS = 32  # CRNN output length for a 128-pixel-wide input


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 64
    updates: int = 1500
    warmup_updates: int = 100
    evaluate_every: int = 100
    patience: int = 6  # stop after this many evaluations without a better score
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    gradient_clip: float = 5.0
    iiit_share_in_c: float = 0.25
    seed: int = 20261203


class Source:
    """Return shuffled crops, reshuffling each time all have been used."""

    def __init__(self, crops: list[Crop], rng: np.random.Generator, *, add_lines: bool) -> None:
        if not crops:
            raise ValueError("no training crops were found")
        self.crops, self.rng, self.add_lines = crops, rng, add_lines
        self._order: list[int] = []

    def take(self, count: int) -> list[tuple[np.ndarray, str]]:
        batch = []
        for _ in range(count):
            if not self._order:
                self._order = self.rng.permutation(len(self.crops)).tolist()
            crop = self.crops[self._order.pop()]
            image = augment(crop, self.rng, add_lines=self.add_lines)
            batch.append((image, normalise(crop.label)))
        return batch


def build_sources(
    run: str,
    model: nn.Module,
    config: TrainingConfig,
    rng: np.random.Generator,
    *,
    save_filter: bool = True,
) -> tuple[list[tuple[Source, int]], dict[str, int]]:
    """Return each data source with its number of crops per batch, plus the counts.

    ``save_filter`` controls whether the list of filtered-out IIIT-5K crops is saved.
    """
    vocab = model.cfg["vocab"]
    all_iiit = load_iiit("train")
    iiit = [crop for crop in all_iiit if is_trainable(crop, vocab, TIME_STEPS)]
    counts = {"iiit_train": len(all_iiit), "iiit_trainable": len(iiit)}
    if run == "B":
        return [(Source(iiit, rng, add_lines=False), config.batch_size)], counts

    iiit = filter_iiit(iiit, predict(TorchTextRecogniser(model), iiit), save=save_filter)
    all_cord = load_cord("train", with_margin=True)
    cord = [crop for crop in all_cord if is_trainable(crop, vocab, TIME_STEPS)]
    counts |= {
        "iiit_after_filter": len(iiit),
        "cord_train": len(all_cord),
        "cord_trainable": len(cord),
    }
    iiit_count = round(config.batch_size * config.iiit_share_in_c)
    sources = [
        (Source(iiit, rng, add_lines=False), iiit_count),
        (Source(cord, rng, add_lines=True), config.batch_size - iiit_count),
    ]
    return sources, counts


def set_training_mode(model: nn.Module) -> None:
    """Train the weights, but keep the pretrained batch-norm statistics.

    The batches mix very different images, which could make new statistics unreliable.
    """
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def learning_rate_factor(update: int, config: TrainingConfig) -> float:
    """Increase the learning rate during warmup, then reduce it along a cosine curve."""
    if update < config.warmup_updates:
        return (update + 1) / config.warmup_updates
    remaining = max(config.updates - config.warmup_updates, 1)
    progress = min((update - config.warmup_updates) / remaining, 1)
    return 0.5 * (1 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", choices=("B", "C"))
    parser.add_argument("--time-only", type=int, metavar="UPDATES")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    config = TrainingConfig()
    torch.set_num_threads(args.threads)
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)

    model = load_recogniser()
    recogniser = TorchTextRecogniser(model)
    # A timing run saves nothing, not even the list of filtered-out crops.
    sources, counts = build_sources(
        args.run, model, config, rng, save_filter=not args.time_only
    )
    model.exportable = False
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda update: learning_rate_factor(update, config)
    )
    settings = recogniser.config
    print("training crops:", counts, flush=True)

    def train_once() -> float:
        batch = [item for source, count in sources for item in source.take(count)]
        pixels = np.stack(
            [
                to_model_input(
                    image,
                    settings.input_size,
                    settings.mean,
                    settings.std,
                    symmetric_padding=False,
                )
                for image, _ in batch
            ]
        )
        set_training_mode(model)
        loss = model(torch.from_numpy(pixels), target=[label for _, label in batch])["loss"]
        if not torch.isfinite(loss):
            raise RuntimeError("training stopped: the loss is not a finite number")
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        optimiser.step()
        schedule.step()
        return float(loss.detach())

    if args.time_only:
        started = time.perf_counter()
        losses = [train_once() for _ in range(args.time_only)]
        seconds = (time.perf_counter() - started) / args.time_only
        print(
            f"{seconds:.2f} s per update, so about {seconds * config.updates / 60:.0f} min "
            f"for {config.updates} updates (evaluation not included)"
        )
        print("losses:", [round(loss, 3) for loss in losses])
        return

    iiit_val, cord_val = load_iiit("val"), load_cord("val")

    def evaluate() -> tuple[SelectionScores, dict]:
        metrics = {"iiit5k": score(recogniser, iiit_val), "cord": score(recogniser, cord_val)}
        return SelectionScores.from_metrics(metrics["iiit5k"], metrics["cord"]), metrics

    baseline, baseline_metrics = evaluate()
    print("A:", baseline, f"mean={baseline.mean:.2f}", flush=True)

    CHECKPOINTS.mkdir(exist_ok=True)
    checkpoint = CHECKPOINTS / f"{args.run}.pt"
    log: dict[str, object] = {
        "run": args.run,
        "config": asdict(config),
        "threads": args.threads,
        "torch": torch.__version__,
        "training_crops": counts,
        "baseline_A": {"scores": asdict(baseline), "metrics": baseline_metrics},
        "finished": False,
        "stopped_early": False,
        "history": [],
    }
    log_path = REPORTS / f"training_{args.run}.json"

    def save_log() -> None:
        log_path.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")

    best_key: tuple[bool, float] | None = None
    without_improvement = 0
    recent_losses: list[float] = []
    started = time.perf_counter()
    for update in range(1, config.updates + 1):
        recent_losses.append(train_once())
        if update % config.evaluate_every and update != config.updates:
            continue
        scores, metrics = evaluate()
        # Prefer checkpoints that meet the limits. If none do, save the best anyway so
        # the result can be reported. Selection will still reject it.
        allowed = is_allowed(scores, baseline)
        key = (allowed, scores.mean)
        improved = best_key is None or key > best_key
        entry = {
            "update": update,
            "mean_loss": round(float(np.mean(recent_losses)), 4),
            "scores": asdict(scores),
            "mean_score": round(scores.mean, 3),
            "allowed": allowed,
            "minutes": round((time.perf_counter() - started) / 60, 1),
        }
        log["history"].append(entry)  # type: ignore[attr-defined]
        recent_losses = []
        if improved:
            best_key, without_improvement = key, 0
            torch.save(model.state_dict(), checkpoint)
            log["best"] = {**entry, "checkpoint": checkpoint.name, "metrics": metrics}
        else:
            without_improvement += 1
        save_log()
        print(json.dumps(entry), "(best so far)" if improved else "", flush=True)
        if without_improvement >= config.patience:
            # Running out of patience at the last evaluation is not an early stop.
            log["stopped_early"] = update < config.updates
            break

    log["finished"] = True
    log["updates_completed"] = update
    log["total_minutes"] = round((time.perf_counter() - started) / 60, 1)
    save_log()
    print("finished:", log["total_minutes"], "minutes", flush=True)


if __name__ == "__main__":
    main()
