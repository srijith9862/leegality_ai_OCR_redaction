"""Compare redaction settings on all CORD validation pages.

Each detector check runs once per page and its regions are saved. Every combination of
extra views and mask sizes can then be compared without running the model again.

This measures the first mask, before inpainting and repeat checks. It uses labelled
words only, so missed text without a label must be checked by eye. Test data is never
loaded.

Run from the project root:
    python -m training.tune_redaction
"""

from __future__ import annotations

import argparse
import itertools
import json
import time

import cv2
import numpy as np

from textrecognizer import OCREngine
from textrecognizer.redaction import build_mask, count_areas
from textrecognizer.views import VIEWS
from training import ROOT
from training.data.cord import Page, load_pages

EXPAND_RATIOS = (0.0, 0.1, 0.2, 0.3, 0.4)
MIN_EXPAND = 2
THRESHOLDS = (0.1, 0.05, 0.02)
FULLY_COVERED = 0.995  # allows for rounding along slanted label edges
UNTOUCHED = 0.10
CACHE = ROOT / "outputs/redaction_regions.npz"


def collect_regions(engine: OCREngine, pages: list[Page]) -> tuple[dict, dict[str, float]]:
    """Run each check on every page. Also return the mean seconds per page for each."""
    detector = engine.detector
    regions: dict[str, np.ndarray] = {}
    seconds: dict[str, float] = {}

    for threshold in THRESHOLDS:
        detector.redaction_threshold = threshold
        started = time.perf_counter()
        for index, page in enumerate(pages):
            regions[f"base@{threshold}|{index}"] = detector.detect(page.image).redaction
        seconds[f"base@{threshold}"] = (time.perf_counter() - started) / len(pages)

    detector.redaction_threshold = engine.redactor.settings.threshold
    for name, view in VIEWS.items():
        started = time.perf_counter()
        for index, page in enumerate(pages):
            regions[f"{name}|{index}"] = view(detector, page.image)
        seconds[name] = (time.perf_counter() - started) / len(pages)
    return regions, seconds


def word_coverage(page: Page, mask: np.ndarray) -> np.ndarray:
    """Return the fraction of each labelled word's area covered by the mask."""
    height, width = mask.shape
    result = []
    for word in page.words:
        top, left, bottom, right = word.box
        top, left = max(top, 0), max(left, 0)
        bottom, right = min(bottom + 1, height), min(right + 1, width)
        if bottom <= top or right <= left:
            continue
        shape = np.zeros((bottom - top, right - left), dtype=np.uint8)
        corners = np.array(word.quad, dtype=np.int32) - [left, top]
        cv2.fillPoly(shape, [corners.astype(np.int32)], 1)
        inside = shape.astype(bool)
        if inside.any():
            result.append(float((mask[top:bottom, left:right][inside] > 0).mean()))
    return np.array(result)


def summarise(pages: list[Page], regions: dict, sources: tuple[str, ...], ratio: float) -> dict:
    coverage, shares, extra_areas = [], [], 0
    for index, page in enumerate(pages):
        height, width = page.image.shape[:2]
        combined = np.concatenate([regions[f"{source}|{index}"] for source in sources])
        mask = build_mask(combined, height, width, expand_ratio=ratio, min_expand=MIN_EXPAND)
        coverage.append(word_coverage(page, mask))
        shares.append(float((mask > 0).mean()))
        if len(sources) > 1:
            # Count new regions that the first source barely covers.
            base = build_mask(
                regions[f"{sources[0]}|{index}"],
                height,
                width,
                expand_ratio=ratio,
                min_expand=MIN_EXPAND,
            )
            others = np.concatenate([regions[f"{s}|{index}"] for s in sources[1:]])
            new = [box for box in others if _covered(box, base) < UNTOUCHED]
            if new:
                extra_areas += count_areas(np.array(new), height, width)
    words = np.concatenate(coverage)
    return {
        "sources": list(sources),
        "expand_ratio": ratio,
        "words": len(words),
        "words_not_fully_covered": int((words < FULLY_COVERED).sum()),
        "words_not_fully_covered_percent": round(100 * float((words < FULLY_COVERED).mean()), 2),
        "words_untouched": int((words < UNTOUCHED).sum()),
        "pages_with_a_word_not_fully_covered": sum(
            bool((page < FULLY_COVERED).any()) for page in coverage
        ),
        "mean_page_masked_percent": round(100 * float(np.mean(shares)), 2),
        "max_page_masked_percent": round(100 * float(np.max(shares)), 2),
        "new_areas_found_by_views": extra_areas,
    }


def _covered(box: np.ndarray, mask: np.ndarray) -> float:
    height, width = mask.shape
    left, top, right, bottom = np.round(box * [width, height, width, height]).astype(int)
    part = mask[top : max(bottom, top + 1), left : max(right, left + 1)]
    return float((part > 0).mean()) if part.size else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reuse", action="store_true", help="reuse the saved regions")
    args = parser.parse_args()

    pages = list(load_pages("val"))
    if args.reuse:
        with np.load(CACHE) as saved:
            regions = {key: saved[key] for key in saved.files if key != "seconds"}
            seconds = json.loads(str(saved["seconds"]))
    else:
        regions, seconds = collect_regions(OCREngine.from_pretrained(ROOT / "models"), pages)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CACHE, seconds=json.dumps(seconds), **regions)

    results = [
        summarise(pages, regions, (f"base@{threshold}",), ratio)
        for threshold in THRESHOLDS
        for ratio in EXPAND_RATIOS
    ]
    for size in range(1, len(VIEWS) + 1):
        for views in itertools.combinations(VIEWS, size):
            for ratio in EXPAND_RATIOS:
                results.append(summarise(pages, regions, ("base@0.05", *views), ratio))

    report = {
        "validation_pages": len(pages),
        "fully_covered_means_at_least": FULLY_COVERED,
        "untouched_means_less_than": UNTOUCHED,
        "minimum_expansion_px": MIN_EXPAND,
        "mean_seconds_per_page_for_each_check": {k: round(v, 3) for k, v in seconds.items()},
        "results": results,
    }
    (ROOT / "reports/redaction_tuning.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(report["mean_seconds_per_page_for_each_check"])
    print("checks | expand | words not fully covered | untouched | pages | masked % | new areas")
    for item in results:
        print(
            "+".join(item["sources"]),
            item["expand_ratio"],
            f"{item['words_not_fully_covered']} ({item['words_not_fully_covered_percent']}%)",
            item["words_untouched"],
            item["pages_with_a_word_not_fully_covered"],
            item["mean_page_masked_percent"],
            item["new_areas_found_by_views"],
            sep=" | ",
        )


if __name__ == "__main__":
    main()
