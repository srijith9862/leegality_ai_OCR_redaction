# Redaction results and visual review

All choices were made using CORD **validation** pages. The detailed results are in
`redaction_tuning.json` (first mask, 100 pages) and `redaction_comparison.json`
(complete redaction, 20 pages). The images are not included, because they contain CORD
data.

## What helped

These results measure the first mask on 100 pages with 2,186 labelled words. A word is
"not fully covered" when less than 99.5% of its labelled area is masked.

| Setting | Not fully covered | Less than 10% covered | Mean page area masked |
|---|---:|---:|---:|
| No expansion | 1,344 | 6 | 7.0% |
| 20% expansion (first version) | 59 | 6 | 9.3% |
| 30% expansion | 15 | 5 | 10.7% |
| **30% + rotated + padded views (chosen)** | **4** | **1** | 12.5% |
| 30% + rotated, padded and tiled views | 3 | 0 | 12.7% |

Except for expansion, these rows use a 0.05 detection threshold. The minimum expansion
is always 2 pixels, even in the "No expansion" row.

- **Larger margins made the biggest difference.** With 30% expansion, lowering the
  detection threshold from 0.10 to 0.02 only changed the count from 16 to 15.
- **Rotated and padded views** found more text. Each took about 1.2 seconds per page
  on the test laptop.
- **Tiles** took about 4.9 seconds per page and only fixed one more labelled word that
  was not fully covered. They were not used.
- **Using the extra views in repeat checks** did not improve labelled coverage on the
  20 pages below. It increased the median redaction time from 5.1 to 7.7 seconds, and
  the 95th percentile from 6.8 to 15.0 seconds. It was not used.
- **Telea and Navier-Stokes inpainting** were compared on eight pages with the same
  masks. Telea was kept because Navier-Stokes did not look better. Navier-Stokes also
  left two detections on one page. This comparison slightly favours Telea, because it
  was used to create the masks. The comparison script is not part of the project.

These choices balance coverage, masked area and time. They are not the settings with
the fewest missed words: adding tiles had slightly better coverage, but was much slower.

## Visual check

Claude, the AI assistant, compared the original and redacted versions of 20 pages
chosen at random (seed 20261204). This was not an independent human review. Every page
was checked at reduced size. Selected areas on six pages were also checked at full size.
Text already blurred in CORD was not counted.

| Result | Pages |
|---|---:|
| No clearly readable letters or words seen | 17 of 20 |
| Parts of letters or words were still visible | **3 of 20** |

| Page | What was still visible |
|---|---|
| `val/0059` | Part of `SIMP` in a line cut off by the bottom of the receipt |
| `val/0081` | The cut-off letters `KA` at the bottom of the image |
| `val/0096` | Parts of large, sideways `D'crepes` branding |

Two other marks were seen but not counted as readable text: an apostrophe beside blurred
text on `val/0018`, and part of a logo on `val/0072`.

The first count, made at reduced size, was 18 of 20. The full-size check found the
letters on `val/0081`, so the count was corrected. Other small marks could also have
been missed, because the full-size check did not include every part of every page.

**None of the three pages produced a warning.** The repeat check uses the same detector,
so it can miss the same text again. **No warning does not mean all text has been
removed.** Sensitive documents still need to be checked by a person.

Some filled areas look streaky, especially near dashed lines. Removing text was more
important than preserving the background.

## Not tested

Tesseract was planned as a separate check for remaining text. Its installer passed its
checksum, but did not finish within the time limit, probably because Windows was waiting
for administrator approval. It was not installed, so no Tesseract comparison was made.
