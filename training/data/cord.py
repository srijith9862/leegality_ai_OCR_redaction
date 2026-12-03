"""Read CORD pages, check their labels and save the page manifests.

The official splits are separate pages, so word crops never share a page across
splits. Only the first of four training files is used, to limit the download.

Run from the project root:
    python -m training.data.cord
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq
from doctr.datasets import VOCABS
from PIL import Image

from training import ROOT

RAW = ROOT / "data/raw/cord"
FILES = {
    "train": "train-00000-of-00004-b4aaeceff1d90ecb.parquet",
    "val": "validation-00000-of-00001-cc3c5779fe22e8ca.parquet",
    "test": "test-00000-of-00001-9c204eb3f4e11791.parquet",
}
VOCAB = VOCABS["french"]


@dataclass(frozen=True)
class Word:
    text: str
    quad: tuple[tuple[int, int], ...]  # four (x, y) corners, starting at the top left

    @property
    def box(self) -> tuple[int, int, int, int]:
        """Upright box around the corners: top, left, bottom, right."""
        xs = [x for x, _ in self.quad]
        ys = [y for _, y in self.quad]
        return min(ys), min(xs), max(ys), max(xs)


@dataclass(frozen=True)
class Page:
    page_id: str
    image: np.ndarray  # RGB
    words: tuple[Word, ...]
    pixel_hash: str


def load_pages(split: str) -> Iterator[Page]:
    """Yield pages one at a time, so a whole split is never held in memory."""
    index = 0
    for batch in pq.ParquetFile(RAW / FILES[split]).iter_batches(batch_size=4):
        for row in batch.to_pylist():
            with Image.open(io.BytesIO(row["image"]["bytes"])) as source:
                image = np.asarray(source.convert("RGB"))
            truth = json.loads(row["ground_truth"])
            words = tuple(
                Word(
                    word["text"],
                    tuple((word["quad"][f"x{i}"], word["quad"][f"y{i}"]) for i in range(1, 5)),
                )
                for line in truth["valid_line"]
                for word in line["words"]
            )
            digest = hashlib.sha256(repr(image.shape).encode() + image.tobytes()).hexdigest()
            # Use the row number because image_id is not guaranteed to be unique.
            yield Page(f"{split}/{index:04d}", image, words, digest)
            index += 1


def main() -> None:
    manifests = ROOT / "reports/manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "source": "naver-clova-ix/cord-v2",
        "licence": "CC BY 4.0",
        "train_note": "first of four training files only",
        "near_duplicates_checked": False,
        "splits": {},
    }
    by_hash: dict[str, list[str]] = defaultdict(list)
    for split in FILES:
        stats: Counter[str] = Counter()
        outside: Counter[str] = Counter()
        sizes: list[int] = []
        rows: list[tuple[str, int, str]] = []
        for page in load_pages(split):
            height, width = page.image.shape[:2]
            by_hash[page.pixel_hash].append(page.page_id)
            rows.append((page.page_id, len(page.words), page.pixel_hash))
            sizes.append(max(height, width))
            stats["pages"] += 1
            for word in page.words:
                top, left, bottom, right = word.box
                stats["words"] += 1
                stats["empty_text"] += not word.text.strip()
                stats["text_with_spaces"] += any(c.isspace() for c in word.text)
                stats["longer_than_32"] += len(word.text) > 32
                stats["with_lowercase"] += any(c.islower() for c in word.text)
                stats["with_digit"] += any(c.isdigit() for c in word.text)
                stats["empty_box"] += bottom <= top or right <= left
                stats["outside_image"] += top < 0 or left < 0 or bottom > height or right > width
                unknown = [c for c in word.text if c not in VOCAB and not c.isspace()]
                stats["outside_vocab_words"] += bool(unknown)
                outside.update(unknown)
        with (manifests / f"cord_{split}.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["page", "labelled_words", "pixel_sha256"])
            writer.writerows(rows)
        report["splits"][split] = {  # type: ignore[index]
            **stats,
            "longest_side_median": int(np.median(sizes)),
            "longest_side_max": max(sizes),
            "outside_vocab_characters": dict(outside.most_common(20)),
        }
    duplicates = [pages for pages in by_hash.values() if len(pages) > 1]
    cross_split = [p for p in duplicates if len({x.split("/")[0] for x in p}) > 1]
    report["exact_duplicate_groups"] = len(duplicates)
    report["exact_duplicates_across_splits"] = cross_split
    (ROOT / "reports/cord_data.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
