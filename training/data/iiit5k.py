"""Check IIIT-5K and save reproducible split manifests.

Case-sensitive labels come from the ``chars`` column in the character-box files.
``GroundTruth`` contains the same text in uppercase, so it is used only as a check.

Run from the project root:
    python -m training.data.iiit5k
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

RAW = Path("data/raw/iiit5k/extracted")
IMAGES = RAW / "IIIT5K-Word_V3.0" / "IIIT5K"
MANIFESTS = Path("reports/manifests")
SEED = 20261201
VAL_FRACTION = 0.10


@dataclass(frozen=True)
class Sample:
    name: str  # for example, "train/1009_2.png"
    label: str  # case-sensitive

    @property
    def path(self) -> Path:
        return IMAGES / self.name

    @property
    def group(self) -> str:
        """Filename prefix, treated as a likely source-image ID."""
        return Path(self.name).stem.split("_")[0]


def _rows(filename: str) -> list[dict[str, str]]:
    with (RAW / filename).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_official(split: str) -> list[Sample]:
    """Load the official train or test split and check its labels."""
    words = {row["ImgName"]: row["GroundTruth"] for row in _rows(f"{split}data.csv")}
    cased = {row["ImgName"]: row["chars"] for row in _rows(f"{split}CharBound.csv")}
    if words.keys() != cased.keys():
        raise ValueError(f"{split}: the two label files list different images")
    different = [name for name in words if words[name].upper() != cased[name].upper()]
    if different:
        raise ValueError(f"{split}: labels differ beyond case: {different[:5]}")
    return [Sample(name, cased[name]) for name in sorted(cased)]


def split_validation(samples: list[Sample]) -> tuple[list[Sample], list[Sample]]:
    """Hold out about 10% of crops, keeping each filename-prefix group together."""
    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[sample.group].append(sample)
    order = sorted(groups)
    random.Random(SEED).shuffle(order)

    target = round(len(samples) * VAL_FRACTION)
    held_out: set[str] = set()
    count = 0
    for group in order:
        if count >= target:
            break
        # Skip a group that would go well over the target.
        if count + len(groups[group]) > target * 1.05:
            continue
        held_out.add(group)
        count += len(groups[group])
    train = [sample for sample in samples if sample.group not in held_out]
    val = [sample for sample in samples if sample.group in held_out]
    return train, val


def pixel_hash(path: Path) -> str:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return hashlib.sha256(repr(rgb.size).encode() + rgb.tobytes()).hexdigest()


def write_manifest(
    path: Path, samples: list[Sample], hashes: dict[str, str], training_groups: set[str]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["image", "group", "group_in_training", "pixel_sha256"])
        for sample in samples:
            writer.writerow(
                [
                    sample.name,
                    sample.group,
                    int(sample.group in training_groups),
                    hashes[sample.name],
                ]
            )


def main() -> None:
    official_train = load_official("train")
    test = load_official("test")
    train, val = split_validation(official_train)
    splits = {"train": train, "val": val, "test": test}

    hashes = {s.name: pixel_hash(s.path) for part in splits.values() for s in part}
    split_of = {s.name: name for name, part in splits.items() for s in part}
    by_hash: dict[str, list[str]] = defaultdict(list)
    for name, digest in hashes.items():
        by_hash[digest].append(name)
    duplicates = [names for names in by_hash.values() if len(names) > 1]
    cross_split = [n for n in duplicates if len({split_of[name] for name in n}) > 1]
    if cross_split:
        raise ValueError(f"exact duplicates across splits: {cross_split}")

    train_groups = {s.group for s in train}
    official_groups = {s.group for s in official_train}
    if train_groups & {s.group for s in val}:
        raise AssertionError("train and validation share a filename prefix")

    MANIFESTS.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        # For test crops, also treat validation prefixes as seen: validation is used
        # to choose models, so those crops are not independent either.
        seen = official_groups if name == "test" else train_groups
        write_manifest(MANIFESTS / f"iiit5k_{name}.csv", part, hashes, seen)

    labels = [s.label for part in splits.values() for s in part]
    report = {
        "seed": SEED,
        "counts": {name: len(part) for name, part in splits.items()},
        "labels_with_lowercase": sum(any(c.islower() for c in x) for x in labels),
        "non_alphanumeric_characters": sorted({c for x in labels for c in x if not c.isalnum()}),
        "longest_label": max(map(len, labels)),
        "exact_duplicate_groups": len(duplicates),
        "exact_duplicates_across_splits": len(cross_split),
        "near_duplicates_checked": False,
        "official_train_test_overlap_by_filename_prefix": {
            "prefixes": len(official_groups & {s.group for s in test}),
            "official_train_crops": sum(
                s.group in {t.group for t in test} for s in official_train
            ),
            "test_crops": sum(s.group in official_groups for s in test),
            "test_crops_with_unseen_prefix": sum(
                s.group not in official_groups for s in test
            ),
        },
    }
    Path("reports/iiit5k_data.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
