"""Compare the engine with docTR's own pipeline on CORD validation pages.

Checks for differences in resizing, padding, box creation, cropping, decoding and
wide-crop handling. docTR is the reference here, not the correct answer.

Run from the project root:
    python -m training.compare_engine
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from doctr.models import detection_predictor, recognition_predictor  # noqa: E402

from textrecognizer import OCREngine  # noqa: E402
from textrecognizer.recognition import MAX_ASPECT_RATIO, extract_crop  # noqa: E402
from training.data.cord import load_pages  # noqa: E402


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return overlap / (area_a[:, None] + area_b[None] - overlap)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pages", type=int, default=20)
    args = parser.parse_args()

    engine = OCREngine.from_pretrained("models")
    doctr_detect = detection_predictor("fast_base", pretrained=True)
    doctr_read = recognition_predictor("crnn_mobilenet_v3_large", pretrained=True)

    totals = {
        "doctr_boxes": 0,
        "engine_boxes": 0,
        "boxes_matched_iou_0.9": 0,
        "crops": 0,
        "same_text_on_same_crops": 0,
        "wide_crops": 0,
        "same_text_on_wide_crops": 0,
    }
    ious: list[float] = []
    different: list[dict[str, object]] = []
    for page in itertools.islice(load_pages("val"), args.pages):
        reference = np.asarray(doctr_detect([page.image])[0]["words"])[:, :4].astype(np.float64)
        ours = engine.detector.detect(page.image).words
        totals["doctr_boxes"] += len(reference)
        totals["engine_boxes"] += len(ours)
        if len(reference) and len(ours):
            # Keep only mutual best matches, so each box is counted once.
            scores = iou_matrix(reference, ours)
            best = scores.argmax(axis=1)
            mutual = scores.argmax(axis=0)[best] == np.arange(len(reference))
            matched = scores[np.arange(len(reference)), best][mutual]
            ious.extend(matched.tolist())
            totals["boxes_matched_iou_0.9"] += int((matched >= 0.9).sum())

        # Use docTR's boxes for both recognisers, so only reading is compared here.
        crops = [extract_crop(page.image, box) for box in reference]
        if not crops:
            continue
        expected = [text for text, _ in doctr_read([crop.copy() for crop in crops])]
        actual = [text for text, _ in engine.recogniser.read(crops)]
        for crop, want, got in zip(crops, expected, actual, strict=True):
            wide = crop.shape[1] / crop.shape[0] > MAX_ASPECT_RATIO
            totals["crops"] += 1
            totals["wide_crops"] += wide
            totals["same_text_on_same_crops"] += want == got
            totals["same_text_on_wide_crops"] += wide and want == got
            if want != got:
                different.append(
                    {"page": page.page_id, "wide": wide, "doctr": want, "engine": got}
                )

    report = {
        "validation_pages": args.pages,
        **totals,
        "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
        "min_iou": round(float(np.min(ious)), 4) if ious else None,
        "different_text": different,
    }
    text = json.dumps(report, indent=2, ensure_ascii=True)
    Path("reports/engine_vs_doctr.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
