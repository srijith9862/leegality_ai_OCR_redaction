# Data report

Checked on 2026-12-01. Detailed counts are in `iiit5k_data.json` and `cord_data.json`.
The manifests contain image or page IDs, split information, pixel checksums and, for
CORD, label counts. They do not contain images or label text. Raw data is not in Git
and must not be included in the submission ZIP.

## Sources

| Dataset | Downloaded file | SHA-256 |
|---|---|---|
| IIIT-5K, from [Kaggle](https://www.kaggle.com/datasets/prathmeshzade/iiit5k-words), linked in the brief | `archive.zip` (112.9 MB) | `732aa2e1f8e6a8a49c7c2f7ea793843c88b4b5e736cc06210e48646bae69ad0c` |
| CORD v2 train, file 1 of 4, from [Hugging Face](https://huggingface.co/datasets/naver-clova-ix/cord-v2) | `train-00000-of-00004-b4aaeceff1d90ecb.parquet` (490.2 MB) | `da3994eee1bf9bd3c57f0d53a72c3a6812c8696c5ba26245987949ddf73483cc` |
| CORD v2 validation | `validation-00000-of-00001-cc3c5779fe22e8ca.parquet` (242.1 MB) | `0d0f6dac11fdcc549de2746aa9f53136a3bc22a2a1aff2b0b847f7622ad60c15` |
| CORD v2 test | `test-00000-of-00001-9c204eb3f4e11791.parquet` (234.2 MB) | `51c65f1788faff392abe2a0b55b023eb23e9be551c509138eaa3a832514224e7` |

**Terms:** the IIIT-5K uploader on Kaggle lists Apache 2.0, but no licence from the
original authors was found. The dataset README asks users to cite Mishra, Alahari and
Jawahar (BMVC 2012). Treat the original licence as unclear and do not redistribute the
images. CORD is listed as CC BY 4.0; credit NAVER CLOVA and the original authors.

To reproduce the splits, unpack the IIIT-5K ZIP into `data/raw/iiit5k/extracted/` and
put the CORD files in `data/raw/cord/`. Then run:

```text
python -m training.data.iiit5k
python -m training.data.cord
```

## Splits

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| IIIT-5K word crops | 1,800 | 200 | 3,000 |
| CORD pages | 200 | 100 | 100 |
| CORD labelled words | 4,640 | 2,186 | 2,356 |

IIIT-5K validation is held out from the official training split, with each filename
prefix kept together. Its official test split is unchanged. CORD uses its official
splits, but only the first of four training files. CORD word crops must be made after
this page split.

Each dataset has one group of exact duplicate images, but neither crosses splits.
**Near-duplicates have not been checked.**

## Findings

### IIIT-5K labels do include letter case

`GroundTruth` is all uppercase. The `chars` column contains the same text with its
case kept: `YOU` becomes `You`, for example. The two match for all 5,000 images when
case is ignored, so `chars` is used for training and case-sensitive scoring. No images
are missing or corrupt. The labels contain only letters and digits, so IIIT-5K cannot
teach punctuation or show how well a model reads it.

The CSV files supplied on Kaggle were used. They were not compared with the original
`.mat` files.

### The official IIIT-5K splits share filename prefixes

Names such as `1009_1.png` and `1009_2.png` appear to be crops from the same source
image. Related words with the same prefix support this, but the dataset README does
not define the prefix. It is strong evidence, not proof.

- 509 prefixes appear in both the official training and test splits.
- They cover 1,721 of 2,000 training crops and 2,067 of 3,000 test crops.
- 933 test crops have a prefix that is not in the official training split.
- Within those 509 prefixes, no file number appears in both splits. For example, prefix
  1099 has training files 1-4, 8-11 and 15-18, and test files 5-7, 12-14 and 19-22. This
  fits one numbering per source image, with its words divided between the splits.
- A prefix is not a perfect source ID: the only pixel-identical images in IIIT-5K,
  `train/1050_4.png` and `train/1053_4.png`, have different prefixes. Both are in the
  training split, so this does not leak into validation or test.

Removing the overlapping crops would leave only 279 for training. Keep the official
split, and report results for all 3,000 test crops **and** the 933 with unseen prefixes.
The second group is not guaranteed to be fully independent, and may differ in difficulty.

### CORD does not label all text-like content

Some private areas of the receipts are already blurred. These areas are not labelled
on the three validation pages that were inspected.

In a one-off check, `fast_base` found 258 boxes on the first 12 validation pages. Of
those, **31 (12.0%)** had less than 10% overlap with the labels. On the three inspected
pages, these included blurred text and visible symbols such as `**`. The other nine
pages were not inspected, and the detections were not classified as right or wrong.

- Detection and full OCR precision may look lower because some real text has no label.
- Redaction coverage measures **labelled words only** and can miss unlabelled text.
  It cannot prove that a page contains no visible text, so check pages by eye too.
- Already blurred text does not test how well the system redacts clear text.

### Other CORD checks

- All non-space characters are in docTR's French character set.
- Some labels contain spaces: 92 in train, 50 in validation and 36 in test. The same
  rule is used for every model: spaces are removed from labels and predictions before
  scoring, because the recogniser cannot produce them.
- Three test boxes extend outside their image. Clip them before scoring or cropping.
- The median longest side is 1,296 pixels and the maximum is 4,224. Check small text
  on large pages because the detector resizes each page to fit 1024 x 1024.

## Other limits

- docTR's French character set does not include the rupee sign.
- CORD contains receipts, not every type of financial document. Training and testing
  on it may overstate how well the system works on other documents.
- Handwriting has not been tested.
- docTR's pretraining data may overlap with these public test sets. This has not been
  ruled out.
