"""Run several redaction settings from start to finish on random validation pages.

``tune_redaction`` scores only the first mask. This script also includes inpainting and
repeat checks, and saves before-and-after images to inspect by eye. Those images use
CORD data, so they go in the Git-ignored outputs folder.

Run from the project root:
    python -m training.compare_redaction
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from textrecognizer import EngineSettings, OCREngine, RedactionSettings
from textrecognizer.redaction import Redactor
from training.data.cord import load_pages
from training.tune_redaction import FULLY_COVERED, UNTOUCHED, word_coverage

SEED = 20261204
OUTPUT = Path("outputs/redaction_review")
VIEWS = ("rotated", "padded")
OPTIONS = {
    "first_version": RedactionSettings(expand_ratio=0.2, views=()),
    "larger": RedactionSettings(expand_ratio=0.3, views=()),
    "views": RedactionSettings(expand_ratio=0.3, views=VIEWS),
    "views_and_recheck": RedactionSettings(
        expand_ratio=0.3, views=VIEWS, recheck_with_views=True
    ),
}


class CountingDetector:
    """Pass each call to the real detector, and count the calls."""

    def __init__(self, detector) -> None:
        self.detector = detector
        self.calls = 0

    def detect(self, image: np.ndarray):
        self.calls += 1
        return self.detector.detect(image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages", type=int, default=20)
    args = parser.parse_args()

    pages = list(load_pages("val"))
    chosen = np.random.default_rng(SEED).choice(len(pages), args.pages, replace=False)
    pages = [pages[index] for index in sorted(chosen.tolist())]
    OUTPUT.mkdir(parents=True, exist_ok=True)

    engine = OCREngine.from_pretrained("models", EngineSettings())
    report: dict[str, object] = {
        "seed": SEED,
        "pages": [page.page_id for page in pages],
        "options": {},
    }
    for name, settings in OPTIONS.items():
        detector = CountingDetector(engine.detector)
        redactor = Redactor(detector, settings)
        coverage, shares, seconds, calls, warnings = [], [], [], [], 0
        for page in pages:
            detector.calls = 0
            started = time.perf_counter()
            regions = detector.detect(page.image).redaction
            redacted, mask, messages = redactor.redact(page.image, regions)
            seconds.append(time.perf_counter() - started)
            calls.append(detector.calls)
            warnings += bool(messages)
            coverage.append(word_coverage(page, mask))
            shares.append(float((mask > 0).mean()))
            filename = f"{page.page_id.replace('/', '_')}__{name}.png"
            Image.fromarray(redacted).save(OUTPUT / filename)
        words = np.concatenate(coverage)
        result = {
            "expand_ratio": settings.expand_ratio,
            "views": list(settings.views),
            "recheck_with_views": settings.recheck_with_views,
            "words": len(words),
            "words_not_fully_covered": int((words < FULLY_COVERED).sum()),
            "words_untouched": int((words < UNTOUCHED).sum()),
            "mean_page_masked_percent": round(100 * float(np.mean(shares)), 2),
            "max_page_masked_percent": round(100 * float(np.max(shares)), 2),
            "pages_with_warning": warnings,
            "mean_detector_runs": round(float(np.mean(calls)), 2),
            "seconds_p50": round(float(np.percentile(seconds, 50)), 2),
            "seconds_p95": round(float(np.percentile(seconds, 95)), 2),
        }
        report["options"][name] = result  # type: ignore[index]
        print(name, result, flush=True)

    for page in pages:
        filename = f"{page.page_id.replace('/', '_')}__original.png"
        Image.fromarray(page.image).save(OUTPUT / filename)
    Path("reports/redaction_comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
