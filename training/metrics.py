"""Text recognition metrics and the model-selection rule.

Whitespace is removed from labels and predictions before scoring, because the model's
character set has no space. Every model is scored the same way.

The selection rule was set before models B and C were trained.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from rapidfuzz.distance import Levenshtein

# Numbers with thousands groups (45,500 or 1.250,50) or two decimals (12.00). An
# optional currency sign, "Rp" or "IDR" may come first, along with a minus sign.
AMOUNT = re.compile(
    r"-?(?:Rp\.?|IDR|[$£€¥])?-?"
    r"(?:\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+[.,]\d{2})",
    re.IGNORECASE,
)

# Model-selection rule, in percentage points compared with the pretrained model (A).
MAX_DOCUMENT_DROP = 0.5
MAX_AMOUNT_DROP = 1.0
MIN_MEAN_GAIN = 0.5


def normalise(text: str) -> str:
    return "".join(text.split())


def alphanumeric(text: str) -> str:
    """Lowercase ASCII letters and digits only, as in the usual IIIT-5K benchmark."""
    return re.sub(r"[^0-9a-z]", "", text.lower())


def is_amount(label: str) -> bool:
    return AMOUNT.fullmatch(normalise(label)) is not None


def recognition_metrics(
    labels: Sequence[str],
    predictions: Sequence[str],
    groups: Sequence[str] | None = None,
) -> dict[str, float | int | list[float] | None]:
    """Return word and character metrics. Rates are percentages.

    Edit distances are averages per word, including correct words. ``groups`` are
    source images or pages, used for a 95% bootstrap interval on exact match.

    Character precision and recall come from the shortest edit alignment: matched
    characters divided by all predicted or labelled characters.
    """
    if len(labels) != len(predictions):
        raise ValueError("labels and predictions must have the same length")
    if not labels:
        return {"count": 0}
    truth = [normalise(label) for label in labels]
    guess = [normalise(prediction) for prediction in predictions]

    distances: list[int] = []
    matched = 0
    for expected, actual in zip(truth, guess, strict=True):
        edits = Levenshtein.editops(expected, actual)
        distances.append(len(edits))
        matched += len(expected) - sum(edit.tag in ("delete", "replace") for edit in edits)
    label_characters = sum(map(len, truth))
    predicted_characters = sum(map(len, guess))
    precision = matched / predicted_characters if predicted_characters else 0.0
    recall = matched / label_characters if label_characters else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    exact = np.array([a == b for a, b in zip(truth, guess, strict=True)])
    amounts = np.array([is_amount(label) for label in labels])
    pairs = list(zip(truth, guess, strict=True))
    return {
        "count": len(truth),
        "exact_match": _percent(exact.mean()),
        "exact_match_95ci": grouped_interval(exact, groups) if groups is not None else None,
        "exact_match_ignore_case": _percent(
            np.mean([a.lower() == b.lower() for a, b in pairs])
        ),
        "exact_match_ignore_case_and_punctuation": _percent(
            np.mean([alphanumeric(a) == alphanumeric(b) for a, b in pairs])
        ),
        "character_error_rate": (
            _percent(sum(distances) / label_characters) if label_characters else None
        ),
        "mean_edit_distance": round(float(np.mean(distances)), 4),
        "mean_normalised_edit_distance": round(
            float(
                np.mean(
                    [
                        distance / max(len(a), len(b), 1)
                        for distance, (a, b) in zip(distances, pairs, strict=True)
                    ]
                )
            ),
            4,
        ),
        "character_precision": _percent(precision),
        "character_recall": _percent(recall),
        "character_f1": _percent(f1),
        "amount_count": int(amounts.sum()),
        "amount_exact_match": _percent(exact[amounts].mean()) if amounts.any() else None,
    }


def grouped_interval(
    correct: np.ndarray, groups: Sequence[str], samples: int = 2000, seed: int = 0
) -> list[float]:
    """Return a 95% interval by resampling whole groups, not single words.

    Words from one page are related, so resampling words would look too certain.
    """
    by_group: dict[str, list[bool]] = defaultdict(list)
    for group, value in zip(groups, correct, strict=True):
        by_group[group].append(bool(value))
    hits = np.array([sum(values) for values in by_group.values()])
    sizes = np.array([len(values) for values in by_group.values()])
    chosen = np.random.default_rng(seed).integers(0, len(hits), (samples, len(hits)))
    rates = hits[chosen].sum(axis=1) / sizes[chosen].sum(axis=1)
    return [_percent(value) for value in np.percentile(rates, [2.5, 97.5])]


@dataclass(frozen=True)
class SelectionScores:
    """Validation scores used by the rule, as percentages."""

    iiit: float  # ignoring case and punctuation, as many labels leave punctuation out
    documents: float  # CORD exact match, with case and punctuation
    amounts: float  # CORD amounts, exact match

    @classmethod
    def from_metrics(cls, iiit: dict, cord: dict) -> SelectionScores:
        return cls(
            iiit=iiit["exact_match_ignore_case_and_punctuation"],
            documents=cord["exact_match"],
            amounts=cord["amount_exact_match"],
        )

    @property
    def mean(self) -> float:
        return (self.iiit + self.documents) / 2


def is_allowed(candidate: SelectionScores, baseline: SelectionScores) -> bool:
    """Reject models that read documents or amounts clearly worse than A."""
    # The tiny tolerance stops floating-point error from rejecting an exact limit.
    return (
        candidate.documents >= baseline.documents - MAX_DOCUMENT_DROP - 1e-9
        and candidate.amounts >= baseline.amounts - MAX_AMOUNT_DROP - 1e-9
    )


def choose_model(baseline: SelectionScores, candidates: dict[str, SelectionScores]) -> str:
    """Return "A", or the best allowed candidate if it beats A by enough.

    If two candidates have the same mean, the one listed first is chosen.
    """
    allowed = {
        name: scores
        for name, scores in candidates.items()
        if is_allowed(scores, baseline) and scores.mean >= baseline.mean + MIN_MEAN_GAIN - 1e-9
    }
    return max(allowed, key=lambda name: allowed[name].mean) if allowed else "A"


def _percent(value: float) -> float:
    return round(100 * float(value), 2)
