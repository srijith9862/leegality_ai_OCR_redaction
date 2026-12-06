"""Score the complete engine on CORD pages: finding, reading and redacting text.

The test pages need an explicit flag, and are only for the final run.

Limits of these scores:
* CORD does not label all visible text, so precision can look lower than it really is.
* Redaction coverage checks whether the final mask covered each labelled word. It
  cannot find missed text that has no label, or prove that a page has no text left.

Run from the project root:
    python -m training.evaluate_pipeline
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from textrecognizer import OCREngine
from training import ROOT
from training.data.cord import Page, load_pages
from training.metrics import normalise
from training.tune_redaction import FULLY_COVERED, UNTOUCHED, word_coverage

IOU_THRESHOLD = 0.5


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compare every pair of (top, left, bottom, right) boxes."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return overlap / np.maximum(area_a[:, None] + area_b[None] - overlap, 1e-9)


def match_boxes(labels: np.ndarray, predictions: np.ndarray) -> list[tuple[int, int]]:
    """Match each box at most once, with as many matches as possible.

    When there is a choice, pairs with higher IoU are preferred.
    """
    if len(labels) == 0 or len(predictions) == 0:
        return []
    scores = iou_matrix(labels.astype(float), predictions.astype(float))
    # Adding 1 makes another valid match worth more than any gain in IoU.
    value = np.where(scores >= IOU_THRESHOLD, 1 + scores / (len(labels) + 1), 0)
    rows, columns = linear_sum_assignment(value, maximize=True)
    return [
        (int(row), int(column))
        for row, column in zip(rows, columns, strict=True)
        if scores[row, column] >= IOU_THRESHOLD
    ]


def precision_recall_f1(correct: int, predicted: int, labelled: int) -> dict[str, float]:
    precision = correct / predicted if predicted else 0.0
    recall = correct / labelled if labelled else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        name: round(100 * value, 2)
        for name, value in (("precision", precision), ("recall", recall), ("f1", f1))
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--pages", type=int, help="use only the first N pages")
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="confirm that the system is frozen and the test pages may be used",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--models", type=Path, default=ROOT / "models", help="models folder to evaluate"
    )
    args = parser.parse_args()
    if args.split == "test" and not args.final_test:
        parser.error("the test pages are for the final run only; add --final-test to use them")
    output = args.output or ROOT / f"reports/pipeline_{args.split}.json"
    if args.split == "test" and output.exists():
        parser.error(
            f"{output} already exists. The test pages are used once, so it is never "
            "replaced. Move it first only if a new final run is really intended."
        )

    report = evaluate(OCREngine.from_pretrained(args.models), args.split, args.pages)
    if report is None:
        parser.error("no labelled pages were found")
    text = json.dumps(report, indent=2)
    output.write_text(text + "\n", encoding="utf-8")
    print(text)


def score_page(engine: OCREngine, page: Page) -> dict:
    """Score one page. Pages can be scored in any order, or by several processes."""
    started = time.perf_counter()
    result = engine.process(page.image)
    seconds = time.perf_counter() - started
    height, width = page.image.shape[:2]
    # Use the same clipped labels for detection and redaction.
    words = [
        word
        for word in page.words
        if min(word.box[2], height) > max(word.box[0], 0)
        and min(word.box[3], width) > max(word.box[1], 0)
    ]
    label_boxes = np.array([word.box for word in words]).reshape(-1, 4)
    label_boxes = np.clip(label_boxes, 0, [height, width, height, width])
    predicted_boxes = np.array([word.bounding_box for word in result.words]).reshape(-1, 4)
    matches = match_boxes(label_boxes, predicted_boxes)
    return {
        "labelled": len(words),
        "predicted": len(result.words),
        "found": len(matches),
        "read": sum(
            normalise(words[i].text) == normalise(result.words[j].word) for i, j in matches
        ),
        "warning": bool(result.warnings),
        "coverage": word_coverage(page, result.redaction_mask).tolist(),
        "masked": float((result.redaction_mask > 0).mean()),
        "seconds": seconds,
    }


def evaluate(engine: OCREngine, split: str, pages: int | None = None) -> dict | None:
    """Score the engine on CORD pages. Returns None if no labelled words were found."""
    scores = [score_page(engine, page) for page in itertools.islice(load_pages(split), pages)]
    return summarise(split, scores)


def summarise(split: str, scores: list[dict]) -> dict | None:
    """Combine page scores. Returns None if no labelled words were found."""
    coverage = [np.array(score["coverage"]) for score in scores]
    covered = np.concatenate(coverage) if coverage else np.zeros(0)
    if not len(covered):
        return None
    labelled, predicted, found, read = (
        sum(score[key] for score in scores) for key in ("labelled", "predicted", "found", "read")
    )
    masked = [score["masked"] for score in scores]
    seconds = [score["seconds"] for score in scores]
    return {
        "split": split,
        "pages": len(scores),
        "labelled_words": labelled,
        "engine_words": predicted,
        "iou_threshold": IOU_THRESHOLD,
        # Only words with text count as predictions. Unreadable regions are still redacted.
        "detection": precision_recall_f1(found, predicted, labelled),
        "detection_and_exact_text": precision_recall_f1(read, predicted, labelled),
        "redaction": {
            "words_measured": len(covered),
            "words_not_fully_covered": int((covered < FULLY_COVERED).sum()),
            "words_not_fully_covered_percent": round(
                100 * float((covered < FULLY_COVERED).mean()), 2
            ),
            "words_untouched": int((covered < UNTOUCHED).sum()),
            "pages_with_a_word_not_fully_covered": sum(
                bool((values < FULLY_COVERED).any()) for values in coverage
            ),
            "mean_page_masked_percent": round(100 * float(np.mean(masked)), 2),
            "max_page_masked_percent": round(100 * float(np.max(masked)), 2),
            "pages_with_warning": sum(score["warning"] for score in scores),
        },
        "seconds_per_page": {
            "p50": round(float(np.percentile(seconds, 50)), 3),
            "p95": round(float(np.percentile(seconds, 95)), 3),
        },
        "limits": (
            "CORD does not label all visible text. Precision may look too low, and "
            "redaction coverage cannot show missed text that has no label."
        ),
    }


if __name__ == "__main__":
    main()
