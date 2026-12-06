"""Compare the engine's modes on validation data: CORD pages and IIIT-5K word images.

Each mode runs as the full engine, as a user would run it:
* CORD validation pages: finding, reading and redacting words, as in evaluate_pipeline.
* IIIT-5K validation crops, each given to the engine as a whole image: whether the words
  it reads, joined in reading order, match the label, and whether the redaction covers
  the word's box (the union of the dataset's character boxes).

The work is split into small jobs that run in several processes at once, so times per
page are measured while the processes share the CPU. Compare them between modes only.
Test data is never used. Run from the project root:
    python -m training.compare_modes --workers 6 --threads 1
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from textrecognizer import EngineSettings, OCREngine, RuntimeOptions
from textrecognizer.modes import MODES, mode_directory
from training import ROOT
from training.data.cord import load_pages
from training.data.crops import load_iiit
from training.evaluate_pipeline import score_page, summarise
from training.metrics import normalise
from training.train_detector import clipped_box, word_boxes
from training.tune_redaction import FULLY_COVERED

OUTPUT = ROOT / "reports/modes_val.json"
SHARDS = {"cord": 10, "iiit5k": 10}  # jobs per mode and dataset

_engine: tuple[str, OCREngine] | None = None  # one engine per worker process
_threads = 1


def _start_worker(threads: int) -> None:
    global _threads
    _threads = threads
    cv2.setNumThreads(threads)


def _engine_for(mode: str) -> OCREngine:
    global _engine
    if _engine is None or _engine[0] != mode:
        settings = EngineSettings(runtime=RuntimeOptions(threads=_threads))
        _engine = (mode, OCREngine.from_pretrained(mode_directory(ROOT / "models", mode), settings))
    return _engine[1]


def crop_score(engine: OCREngine, crop, boxes) -> dict:
    result = engine.process(crop.image)
    text = normalise("".join(word.word for word in result.words))
    top, left, bottom, right = (round(float(v)) for v in clipped_box(crop, boxes))
    region = result.redaction_mask[top:bottom, left:right]
    return {
        "exact": text == normalise(crop.label),
        "ignore_case": text.lower() == normalise(crop.label).lower(),
        "covered": bool(region.size) and float((region > 0).mean()) >= FULLY_COVERED,
        "masked": float((result.redaction_mask > 0).mean()),
    }


def run_job(mode: str, dataset: str, shard: int) -> list[dict]:
    engine = _engine_for(mode)
    count = SHARDS[dataset]
    if dataset == "cord":
        return [
            score_page(engine, page)
            for index, page in enumerate(load_pages("val"))
            if index % count == shard
        ]
    boxes = word_boxes("train")  # the official training split holds the validation crops
    crops = load_iiit("val")[shard::count]
    return [crop_score(engine, crop, boxes) for crop in crops]


def summarise_crops(scores: list[dict]) -> dict[str, object]:
    count = len(scores)
    return {
        "crops": count,
        "read_exact_percent": round(100 * sum(s["exact"] for s in scores) / count, 2),
        "read_ignore_case_percent": round(100 * sum(s["ignore_case"] for s in scores) / count, 2),
        "word_fully_redacted_percent": round(100 * sum(s["covered"] for s in scores) / count, 2),
        "mean_image_masked_percent": round(100 * float(np.mean([s["masked"] for s in scores])), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modes", nargs="+", choices=list(MODES), default=list(MODES))
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--threads", type=int, default=1, help="threads per worker")
    args = parser.parse_args()

    jobs = [
        (mode, dataset, shard)
        for mode in args.modes  # grouped by mode, so workers seldom load another engine
        for dataset in ("iiit5k", "cord")
        for shard in range(SHARDS[dataset])
    ]
    started = time.perf_counter()
    with ProcessPoolExecutor(
        args.workers, initializer=_start_worker, initargs=(args.threads,)
    ) as pool:
        results = list(pool.map(run_job, *zip(*jobs, strict=True)))
    report = json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else {}
    for mode in args.modes:
        scores = {
            dataset: [
                score
                for (job_mode, job_dataset, _), result in zip(jobs, results, strict=True)
                if job_mode == mode and job_dataset == dataset
                for score in result
            ]
            for dataset in ("iiit5k", "cord")
        }
        report[mode] = {
            "iiit5k_val": summarise_crops(scores["iiit5k"]),
            "cord_val": summarise("val", scores["cord"]),
        }
        print(mode, json.dumps(report[mode]), flush=True)
    report["run"] = {
        "workers": args.workers,
        "threads_per_worker": args.threads,
        "minutes": round((time.perf_counter() - started) / 60, 1),
    }
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("finished:", report["run"])


if __name__ == "__main__":
    main()
