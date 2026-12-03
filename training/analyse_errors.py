"""Group recognition errors by type, and check whether a model drops punctuation.

Only validation data is used.

Run from the project root:
    python -m training.analyse_errors --model B=checkpoints/B.pt --model C=checkpoints/C.pt
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from training import ROOT
from training.data.crops import Crop, has_punctuation
from training.evaluate import TorchTextRecogniser, evaluation_sets, predict
from training.export_onnx import load_recogniser
from training.metrics import is_amount, normalise


def without_punctuation(text: str) -> str:
    """Keep letters and digits, including accented letters and letter case."""
    return "".join(character for character in normalise(text) if character.isalnum())


def error_type(label: str, prediction: str) -> str | None:
    """Return one error type, or None if the text matches."""
    expected, actual = normalise(label), normalise(prediction)
    if expected == actual:
        return None
    if expected.lower() == actual.lower():
        return "letter case only"
    if without_punctuation(expected).lower() == without_punctuation(actual).lower():
        return "punctuation only (case may differ)"
    if Levenshtein.distance(expected.lower(), actual.lower()) == 1:
        return "one other character"
    return "two or more characters"


def analyse(crops: list[Crop], predictions: list[str]) -> dict:
    types: Counter[str] = Counter()
    edits: Counter[str] = Counter()
    with_punctuation = lost_all_punctuation = 0
    amounts = wrong_amounts = same_digits = lost_separators = 0
    for crop, prediction in zip(crops, predictions, strict=True):
        expected, actual = normalise(crop.label), normalise(prediction)
        kind = error_type(expected, actual)
        if kind:
            types[kind] += 1
            for edit in Levenshtein.editops(expected, actual):
                if edit.tag == "replace":
                    edits[f"{expected[edit.src_pos]} -> {actual[edit.dest_pos]}"] += 1
                elif edit.tag == "delete":
                    edits[f"{expected[edit.src_pos]} -> (missing)"] += 1
                else:
                    edits[f"(added) {actual[edit.dest_pos]}"] += 1
        if has_punctuation(expected):
            with_punctuation += 1
            lost_all_punctuation += not has_punctuation(actual)
        if is_amount(expected):
            amounts += 1
            if kind:
                wrong_amounts += 1
                keeps_digits = [c for c in expected if c.isdigit()] == [
                    c for c in actual if c.isdigit()
                ]
                same_digits += keeps_digits
                lost_separators += keeps_digits and not any(c in ".," for c in actual)

    def percent(part: int, whole: int) -> float | None:
        return round(100 * part / whole, 2) if whole else None

    return {
        "crops": len(crops),
        "errors": sum(types.values()),
        "error_types": dict(types.most_common()),
        "labels_with_punctuation": with_punctuation,
        "of_those_lost_all_punctuation": lost_all_punctuation,
        "of_those_lost_all_punctuation_percent": percent(lost_all_punctuation, with_punctuation),
        "amounts": amounts,
        "wrong_amounts": wrong_amounts,
        "wrong_amounts_with_all_digits_correct": same_digits,
        "wrong_amounts_that_only_lost_every_separator": lost_separators,
        "most_common_edits": dict(edits.most_common(12)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", default=[], metavar="NAME=CHECKPOINT")
    args = parser.parse_args()

    models: dict[str, Path | None] = {"A": None}
    for item in args.model:
        name, separator, path = item.partition("=")
        if not separator or not name or name in models:
            parser.error(f"expected a unique NAME=CHECKPOINT, but got: {item}")
        models[name] = Path(path)

    sets = evaluation_sets("val")
    report = {}
    for name, checkpoint in models.items():
        recogniser = TorchTextRecogniser(load_recogniser(checkpoint))
        report[name] = {
            dataset: analyse(crops, predict(recogniser, crops)) for dataset, crops in sets.items()
        }
    text = json.dumps({"split": "val", "models": report}, indent=2)
    (ROOT / "reports/error_analysis_val.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
