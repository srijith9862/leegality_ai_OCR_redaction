# Text Recognizer

Reads the text in a PNG and creates a copy with the detected text removed. It runs on
CPU only. The engine is a reusable library with a separate command-line tool and
FastAPI service.

![The sample invoice before and after redaction](docs/before_after.png)

*This is a made-up sample, redacted by version 1.4. All 27 words were read correctly and
removed. Inpainting left a dark smudge where "Qty" met the table line below it.*

> **Redaction is not guaranteed to be complete.** In a visual check of 20 validation
> pages, 3 still showed parts of letters or words, with **no warnings**. A person must
> check sensitive documents before they are shared.

## Set up

Tested with **Python 3.14.6 on Windows 11**. Python 3.12 or later should be supported,
but other versions have not been tested. Run these commands from this folder.

**On Windows, extract the ZIP to a short path, such as `C:\ocr`.** Some package files
have long names. In a long path, installation can stop with an `OSError` that mentions
Windows Long Path support. If this happens, move the project to a shorter path, delete
`.venv`, and run the commands again.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-inference.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

**Linux or macOS:**

```sh
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements-inference.txt
./.venv/bin/python -m pip install --no-deps -e .
chmod +x textrecognizer
```

This installs only what is needed to use the engine, CLI and API. The last `pip`
command installs this project in editable mode. It creates the `textrecognizer` program
in `.venv` and lets Python find the code without setting `PYTHONPATH`. It downloads
packaging tools, so it needs internet access. The models stay in `models/`: a
non-editable install would not find them unless `TEXTRECOGNIZER_MODELS` is set.

To run every test, or to train, evaluate or export models, install PyTorch first, from
PyTorch's own package index only, then `requirements.txt` from PyPI. Keeping the two
indexes in separate commands stops a package from being taken from the wrong index:

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2+cpu
```

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then run the editable install as above. The smaller installation uses the headless
OpenCV package, which does not need the graphics libraries that minimal Linux servers
leave out. The full installation uses `opencv-python`, because docTR needs it. Do not
install both in one environment.

**With uv (optional):** `uv.lock` pins the same versions with hashes. For example,
`uv sync --frozen --extra headless --extra api` creates `.venv` with the smaller
installation, and `--extra train` the full one. pip and the requirements files remain
the main, tested way.

The models are included. Once the packages are installed, the engine, CLI and API work
offline. The Unix launcher works in Git Bash on Windows; on Linux it is run by the
automated tests (see [Test](#test)). macOS can be tested on request but was not run.

## Use the command-line tool

**Windows PowerShell:**

```powershell
.\.venv\Scripts\textrecognizer.exe samples\invoice.png
```

**Windows Command Prompt:** always put the filename in quotes.

```bat
textrecognizer.cmd "samples\invoice.png"
```

**Linux, macOS or Git Bash:**

```sh
./textrecognizer samples/invoice.png
```

**In PowerShell, do not use `textrecognizer.cmd` or `./textrecognizer`** (which
PowerShell also runs as `textrecognizer.cmd`) with files you did not name yourself.
PowerShell passes filenames to batch files without quotes, so characters such as `&`
in a filename can run other commands. Quotes do not prevent this. The `.exe` program
does not use Command Prompt, so it is not affected. All launchers ignore Python files
in the current folder and any inherited `PYTHONPATH`.

This creates two files beside the image, replacing any existing files with these names:

- `invoice_text.json`: the words and their boxes. If no words are read, it contains `[]`.
- `invoice_redacted.png`: the redacted image, with the same dimensions as the original.

```json
[{"word": "Sample", "bounding_box": [75, 77, 120, 250]},
 {"word": "Invoice", "bounding_box": [76, 273, 112, 440]}]
```

Boxes use whole pixels in this order: `top, left, bottom, right`. Bottom and right are
exclusive. Warnings and errors go to stderr. Exit codes are `0` for success, `1` for a
model or file-writing error, and `2` for invalid input or incorrect usage, including
images with more than 40 million pixels.

Existing results that are read-only, or a folder with an output file's name, are
refused before anything changes. If a file cannot be saved, for example because it is
open in another program, the previous results are put back. If that also fails, the
error message says where each previous file was kept and which files are from this run.

Several images can be given at once, and the models are loaded only once:
`textrecognizer.exe a.png b.png c.png`. A failed image does not stop the others; the exit
code is that of the first failure.

Use `--models FOLDER`, or set `TEXTRECOGNIZER_MODELS`, to load models from another
folder. The folder must contain both ONNX models and their matching `config.json`.

Use `--mode iiit5k-recogniser` or `--mode iiit5k-both`, or set `TEXTRECOGNIZER_MODE`, to
use another [mode](#modes):

```powershell
.\.venv\Scripts\textrecognizer.exe samples\invoice.png --mode iiit5k-both
```

`--workers N` processes N images at the same time, each in its own process, sharing the
CPU threads between them. Results are printed in the same order as without it.

**More workers were not faster on the test laptop** (4 cores). Eight copies of the
sample invoice took 176 s with 1 worker, 202 s with 2, 231 s with 4 and 269 s with 8. A
repeat with 1 worker then took 324 s, so the laptop's speed changed more than the
differences between these runs, probably because it was hot. Keep the default of 1 on a
computer like this. More workers may help on a computer with more cores and memory, but
that was not measured.

## Use the API

Start the server, after the editable install described in [Set up](#set-up). `-P` stops
Python from importing files from the current folder.

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -P -m textrecognizer_api
```

**Linux or macOS:**

```sh
./.venv/bin/python -P -m textrecognizer_api
```

In another terminal, send an image. On Windows PowerShell, use `curl.exe`:

```powershell
curl.exe -F "image=@samples/invoice.png;type=image/png" http://127.0.0.1:8000/v1/process
```

On Linux or macOS, use `curl` with the same options.

| Endpoint | Response |
|---|---|
| `POST /v1/process` | `words`, `warnings` and `redacted_image_base64` (a PNG encoded as base64) |
| `POST /v1/redact` | Only the redacted PNG, as raw bytes (smaller and faster than base64). The number of warnings is in the `X-Redaction-Warnings` header |
| `GET /health` | `{"status": "ready"}` when the models are loaded |
| `GET /docs` | Interactive API guide; needs internet access to load the page's scripts |

| Error code | Meaning |
|---|---|
| `400` | The image is not a valid PNG, or the request used a host name that is not allowed |
| `408` | The upload stalled for 30 seconds, or took more than 120 seconds in total |
| `413` | The file is over 20 MiB (plus 64 KiB for the form data), or the image has more than 25 million pixels |
| `422` | The `image` field is missing, is not a file, or the upload was cut off |
| `503` | The server is busy; try again after the time in `Retry-After` (30 seconds) |

The API processes one image at a time, with up to 8 more waiting. Further requests get
`503` before their upload is read. Requests whose client disconnected while waiting are
skipped. The server accepts at most 32 connections at once. The pixel limit is lower
than the CLI's (25 million instead of 40 million) because a large page holds up every
request behind it. On the test laptop, a page filled with copies of the sample invoice
took 33 seconds at 40 million pixels and 19 seconds at 25 million, with a peak memory
of about 1.7 GB in both cases. An A4 page scanned at 300 dpi is about 8.7 million
pixels.

Use `--host` and `--port` to change the address, or set `TEXTRECOGNIZER_MODELS` to use
another model folder. `--mode` (or `TEXTRECOGNIZER_MODE`) chooses a [mode](#modes).
`--workers N` starts N server processes, each with its own models and queue, so N images
are processed at once; `TEXTRECOGNIZER_THREADS` sets each one's CPU threads. Each
process needs about 1.2 GB of memory or more. **The API has no authentication.** By default it only accepts
connections from the same computer, and only requests addressed to `127.0.0.1` or
`localhost`, which blocks web pages that try to reach it through DNS rebinding. Add
authentication, HTTPS and rate limits before making it available to others.

Images and recognised text are never logged, and responses are marked `no-store` so
they are not cached. Uploads larger than 1 MB are briefly written to the system's
temporary folder while they are received (FastAPI's normal behaviour), then deleted.

## Use the library

Use the Python from `.venv`, after the editable install described in
[Set up](#set-up).

```python
from pathlib import Path

from textrecognizer import OCREngine, decode_png, encode_png

engine = OCREngine.from_pretrained("models")  # load once, then reuse
result = engine.process(decode_png(Path("samples/invoice.png").read_bytes()))

for item in result.words:
    print(item.word, item.bounding_box)
print(result.warnings)
Path("redacted.png").write_bytes(encode_png(result.redacted_image))
```

To use a [mode](#modes), load its folder:
`OCREngine.from_pretrained(mode_directory(Path("models"), "iiit5k-both"))`, with
`mode_directory` from `textrecognizer.modes`.

ONNX Runtime can be tuned with `RuntimeOptions`, for example
`EngineSettings(runtime=RuntimeOptions(memory_arena=False))`. Turning off the memory
arena lowered peak memory by about 40% on validation pages, but can be slower. Other
execution providers can be listed in `providers`; they need their own ONNX Runtime
package.

Grayscale, scaling and sharpening are available, but off by default. The
[architecture guide](docs/architecture.md#optional-preprocessing) explains how to use
them and add other steps.

## Modes

Version 1.5 can run with three sets of models. The default stays the best one.

| Mode | Detector | Recogniser |
|---|---|---|
| `default` | docTR's pretrained detector | C: trained on filtered IIIT-5K and CORD |
| `iiit5k-recogniser` | docTR's pretrained detector | B: trained on IIIT-5K only |
| `iiit5k-both` | Detector trained on IIIT-5K word images | B |

All three were run as the complete engine on validation data only. The 100 CORD
validation pages measure full pages. The 200 IIIT-5K validation word images were each
given to the engine as a whole image.

| Mode | CORD: words found and read exactly (F1) | CORD: words found (F1) | CORD: mean page masked | CORD: pages with a warning | IIIT-5K images: read exactly | IIIT-5K images: word fully redacted |
|---|---:|---:|---:|---:|---:|---:|
| **`default`** | **86.91%** | 91.24% | **12.61%** | **3** | 2.0% | 5.5% |
| `iiit5k-recogniser` | 83.25% | **92.17%** | **12.61%** | **3** | 1.5% | 5.5% |
| `iiit5k-both` | 44.15% | 49.24% | 97.66% | 99 | **18.0%** | **94.0%** |

- **`default` is the best for documents**, so it remains the default. B reads more
  words wrongly on receipts, because it learned to drop punctuation (see
  [Key decisions](#key-decisions)).
- **`iiit5k-both` is only for single cut-out words.** The pretrained detector finds
  almost no words when one word fills the whole image (4.57% on the IIIT-5K test
  images, in a one-time final run), and the IIIT-5K detector finds 89.17%. But on pages
  it splits each word into several boxes and masks almost the whole page, with a
  warning on 99 of 100 pages. Its reading score is still low, because a word split into
  pieces is rarely joined back exactly.
- All three leave the same 2 labelled CORD words not fully covered. Median times, with 6
  pages processed at once, were 28 s, 28 s and 41 s per page; they are only useful for
  comparing the modes.
- Results are in [`reports/modes_val.json`](reports/modes_val.json). The IIIT-5K
  detector's training log and word-image results are in
  `reports/training_detector.json` and `reports/detector_crops_*.json`.

Choose a mode with `--mode` in the [command-line tool](#use-the-command-line-tool) or
the [API](#use-the-api), with the `TEXTRECOGNIZER_MODE` environment variable, or in the
[library](#use-the-library). Each mode is a folder inside `models/` with its own
`config.json`; shared model files are not copied. `--models models/iiit5k_both` also
works. The mode models are in the submission ZIP. Like the default models, they are not
in Git; recreate them with `python -m training.export_modes`.

## Test

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

On Linux or macOS, use `./.venv/bin/python` instead. With the smaller installation,
tests that need extra packages are skipped.

The project also uses `ruff check .`, `ruff format --check .` and `mypy` (settings are
in `pyproject.toml`). In the project's GitHub repository, a GitHub Actions workflow runs
them, the tests on Linux and Windows with Python 3.12 and 3.14, and the launchers. It
downloads the models from a release of the repository, because they are not in Git. The
workflow is not included in the submission ZIP.

## Results

Settings and models were chosen using validation data. The code was then frozen
(`v0.9-frozen`) before the full test sets were used **once**. No settings were changed
because of the test results. Any later fixes are listed in
[the change log](docs/changes_after_freeze.md).

**The final test results below are for the engine up to version 1.3.** Version 1.4
changed how very wide words are read and how very large pages are redacted, plus some
smaller accuracy fixes. Those changes were checked on validation data and synthetic
images only, because the test sets are used once. See
[Version 1.4 changes](#version-14-changes). Version 1.5 adds two optional
[modes](#modes) with other models; the default models are unchanged.

### Reading words (final test)

| Model | Training data | CORD exact match | CORD amounts | IIIT-5K\* | IIIT-5K unseen prefixes\* |
|---|---|---:|---:|---:|---:|
| A | Pretrained; not trained further | 93.72% | 94.08% | **82.63%** | **72.45%** |
| B | IIIT-5K with its original labels | 88.50% | 87.68% | 79.80% | 67.63% |
| **C (used)** | Filtered IIIT-5K + CORD receipts | **95.46%** | **95.52%** | 81.97% | 71.60% |

\* Ignores letter case and punctuation. These results cover all 3,000 test crops, and
the 933 whose filename prefix is not in the official training split.

"CORD amounts" are words whose label is a whole price or quantity: a number with
thousands groups, such as `45,500`, or with two decimals, such as `12.00`, optionally
after a currency sign (`$`, `Rp`, `IDR` and others). There are 625 in the test set. The
simple pattern in `training/metrics.py` misses some prices written with other
characters, such as `@28,000`, and includes values such as `0.00`.

More results for C, using exact text unless stated otherwise:

| Test set | Exact match (95% interval) | Precision\*\* | Recall\*\* | Mean edit distance | Character error rate |
|---|---:|---:|---:|---:|---:|
| CORD, 2,356 words | 95.46% (94.15-96.59) | 98.86% | 98.83% | 0.060 | 1.25% |
| IIIT-5K, 3,000 words | 71.80% (68.93-74.44) | 90.76% | 91.07% | 0.584 | 11.47% |

\*\* Character precision and recall, after matching each prediction to its label.
IIIT-5K labels leave out visible punctuation, so exact-text results can mark correct
punctuation as an error. Spaces are ignored because the model cannot produce them.

A and C's CORD intervals overlap (A: 92.15-95.24%), but each of those intervals describes
one model on its own. Comparing the two models on the same words is fairer. On
validation, C read 1.42 points more CORD words correctly than A (95% interval 0.55 to
2.33 points): 42 words only C got right, and 11 only A got right. C's checkpoint was
chosen on that same validation data, so this gain may be slightly too high. Per-word
test predictions were not saved, and the test sets are not used again, so there is no
paired test result. These results do not prove that the difference would appear on
other data.

### Full pages (100 CORD test receipts)

| Measure | Precision | Recall | F1 |
|---|---:|---:|---:|
| Finding words (IoU of at least 0.5) | 83.90% | 96.65% | 89.82% |
| Finding words **and** reading the exact text | 78.59% | 90.53% | 84.14% |

| Redaction | Result |
|---|---:|
| Labelled words not fully covered by the final mask | 14 of 2,356 (0.59%) |
| Labelled words less than 10% covered (included above) | 3 |
| Pages with at least one word not fully covered | 9 of 100 |
| Mean page area masked | 13.8% |
| Pages with a warning | **0** |

Only words the engine reports count as predictions. Detected regions that are read as
empty are still redacted, but are left out of precision. CORD does not label all
visible text. This can make precision look too low, and the redaction results cannot
show missed text that has no label. "Fully covered" means at
least 99.5% of the labelled area was masked. It does not prove that the image has no
visible text. See the [redaction review](reports/redaction_review.md).

### CPU speed

Tested on a laptop with an Intel Core i7-1165G7 (4 cores) and 16 GB of memory, using 4
threads. Results are from 20 samples, after 3 warm-up runs. Times vary between computers.

| Part | PyTorch, median | ONNX, median | ONNX, 95th percentile |
|---|---:|---:|---:|
| Detector, one image | 1,305 ms | **1,151 ms** | 1,219 ms |
| Recogniser, 32 words | 70 ms | **44 ms** | 52 ms |
| Full page: read, redact and check | Not measured | **5.16 s** | 7.52 s |

- **Threads:** the median full-page time was 9.60 s with 1 thread, 6.93 s with 2 and
  5.16 s with 4. The engine uses up to 4 threads by default. The thread count limits
  ONNX Runtime only. OpenCV, used for redaction, chooses its own thread count, so the
  1-thread time is not strictly single-threaded.
- **Throughput:** 0.18 full pages per second, with 4 threads.
- **Load time and memory:** models load in about 0.2 s. Peak memory was about 1.2 GB for
  the engine, including the benchmark's validation images. These results are for the
  ONNX engine.
- **PyTorch timings** for the recogniser use A's weights. C has the same architecture,
  so its speed is the same.
- **Model sizes:** the detector is 42.3 MB and the recogniser is 18.1 MB.
- **INT8 was not used.** With 4 threads, dynamic INT8 was only 4% faster for the
  recogniser (42.0 ms compared with 43.9 ms). With 1 or 2 threads it was about 20%
  faster (67.7 ms compared with 85.1 ms, and 37.3 ms compared with 46.7 ms). It lowered
  validation exact match by 0.32 percentage points on CORD and 0.50 on IIIT-5K, so it
  failed the accuracy rule (no more than a 0.30-point drop) at every thread count, and
  the speed rule (at least 15% faster) at the default 4 threads.

- **OpenVINO (version 1.4).** The table above is for ONNX Runtime. In a separate test on
  5 validation pages with 4 threads, OpenVINO took 993 ms per detector run instead of
  1,410 ms, and 52.6 ms instead of 62.8 ms for 32 words, with near-identical outputs.
  It is used when installed; `RuntimeOptions(backend="onnxruntime")` turns it off. Its
  throughput mode was slower than its latency mode, which is the one used.

Redaction uses most of the full-page time. The detector runs three times to find text
for redaction, then at least once more to check the result. Detailed results are in
[`reports/`](reports/).

## Version 1.4 changes

Version 1.4 includes fixes that change the engine's results. They were checked on the
100 CORD validation pages and on synthetic images, not on the test sets. Full details
are in the [change log](docs/changes_after_freeze.md#version-14-changes-that-alter-results).

- **Long numbers:** very wide words are joined by character position. Synthetic long
  numbers read exactly rose from 37 to 49 of 51 on a held-out set.
- **Large pages:** pages longer than 2048 pixels are also checked in tiles. On the 15
  large validation pages, words not fully covered fell from 1 to 0, but those pages
  took about twice as long.
- **Smaller fixes:** exact removal of the detector's padding, no boxes from the padding
  alone, smaller margins for boxes that join a block of text, and white for transparent
  16-bit PNG pixels.
- **Faster CPU inference:** OpenVINO runs the models when installed (it is in the
  requirements). On the test laptop the detector ran about 30% faster, with identical
  validation results.

Smaller docTR detectors, LaMa inpainting, PP-OCR recognisers and OnnxTR were also
tested on validation data and not adopted; the change log gives the numbers.

On the 100 validation pages, version 1.4 left 2 labelled words not fully covered,
compared with 3 for version 1.3. Detection precision rose from 86.46% to 86.57%, and
recall stayed at 96.43%. Exact-text recall moved from 91.90% to 91.86% (one word).

## Key decisions

1. **Filter the IIIT-5K labels.** The dataset's labels leave out visible punctuation:
   for example, `$12.00` is labelled `1200`. B learned to drop punctuation. On
   validation, it removed all punctuation from 10.6% of CORD labels that included it,
   compared with 1.8% for A. C leaves out IIIT-5K training crops where A saw
   punctuation. No labels are changed. The filter may miss some bad labels or remove
   some good ones.
2. **Do not choose a model by IIIT-5K exact match.** On validation, this would have
   picked **B** (84.0%, compared with 79.5% for A and 80.5% for C), the worst model for
   receipts. The selection rule was committed before training. It ignores IIIT-5K case
   and punctuation, limits losses on receipts and amounts, and requires the mean of
   IIIT-5K and receipt scores to beat A by at least 0.5 points (95.985). C's selected
   checkpoint scored 96.195, but only 5 of its 15 checkpoints cleared that bar, and the
   one chosen was picked on the same validation data. IIIT-5K validation is close to
   its ceiling (A and C both scored 95.0% on 200 crops, where one crop is 0.5 points),
   so the gain comes from receipts. `training.evaluate` now records the rule's decision
   in `reports/recognition_val.json`.
3. **Use case-sensitive labels.** IIIT-5K's usual labels are all uppercase, but its
   character labels keep the original case. Apart from case, they match for all 5,000
   images.
4. **Redact detected text even if it cannot be read.** On validation, larger masks
   helped most. Lowering the detection threshold made almost no difference. Rotated and
   padded copies of the page help find sideways and edge text, but take extra time.
5. **Include all detector steps in the ONNX model.** docTR's usual export stops before
   pooling and sigmoid. Both are included here. ONNX and PyTorch found identical boxes
   on 12 validation pages, and read the same text from 400 validation crops.
6. **Follow the written box order in the brief.** Boxes use `top, left, bottom, right`.
   The brief's second example, `[20, 10, 15, 125]`, has its bottom above its top, so it
   does not match the written order.

See the [architecture guide](docs/architecture.md) for more details.

## Train and reproduce the results

Install PyTorch and `requirements.txt` first, as described in [Set up](#set-up). The
datasets are not included. Follow the [data report](reports/data_report.md) to download
them, put them in the correct folders and check their checksums.

The commands below use `python`, so activate `.venv` first or use its full path. Run
them from this folder. **They overwrite files in `reports/`, `checkpoints/` and
`models/`, so work in a copy of this folder.** The test reports are the exception: the
test commands refuse to replace an existing test report, because the test sets are used
once. PyTorch and other library versions can cause small differences. The first model
export downloads docTR's pretrained weights.

```sh
# 1. Check the data and create the same splits
python -m training.data.iiit5k
python -m training.data.cord

# 2. Train B and C, then compare them with A on validation data
python -m training.train B
python -m training.train C
python -m training.evaluate --model B=checkpoints/B.pt --model C=checkpoints/C.pt
python -m training.analyse_errors --model B=checkpoints/B.pt --model C=checkpoints/C.pt

# 3. Export C and check the ONNX models
python -m training.export_onnx --recogniser-checkpoint checkpoints/C.pt
python -m training.verify_onnx    # uses the checkpoint named in models/config.json

# 4. Compare redaction settings and measure CPU speed
python -m training.tune_redaction
python -m training.compare_redaction
python -m training.benchmark --samples 20

# 5. Version 1.5 modes: train the IIIT-5K detector, export both modes, compare them
python -m training.train_detector train
python -m training.export_modes
python -m training.compare_modes --workers 6 --threads 1

# 6. After all choices are final, use the test sets
python -m training.evaluate --split test --final-test --model B=checkpoints/B.pt --model C=checkpoints/C.pt
python -m training.evaluate_pipeline --split test --final-test
```

`training.compare_engine` compares the engine with docTR. The included results use A,
before C was chosen. To reproduce them, export A with
`python -m training.export_onnx --pretrained-recogniser`, then run
`python -m training.compare_engine --pages 100`. Then repeat step 3 to use C again. The selected checkpoint, `checkpoints/C.pt`, is included. B's checkpoint is not, so
train B again before running commands that use it.

Training on the test laptop took 11 minutes for B and 23 minutes for C, including
validation. B stopped early. C ran all 1,500 updates; `reports/training_C.json` says
`"stopped_early": true` only because its patience ran out at the last evaluation. That
has been fixed in `training/train.py`, but the saved log was left as it was produced.
The settings, training history and selected updates are in `reports/training_B.json`
and `reports/training_C.json`.

The IIIT-5K detector (version 1.5) was trained with early stopping on validation word
images; its checkpoint is not included. `python -m training.train_detector check-crops`
scores it on IIIT-5K word images. The mode comparison took 84 minutes with 6 processes.

## Limitations

- **Redaction can miss text.** The remaining text found in the visual check was sideways
  or cut off by an edge. Repeat checks use the same detector and can miss the same text,
  so **no warning does not mean the image is safe to share**.
- **Large pages are slower.** Since version 1.4, pages longer than 2048 pixels are
  also checked in tiles, because small or thin text could stay visible without them.
  This made a 4096 x 2304 page take about 18 seconds instead of 7. Set
  `RedactionSettings(tiles_above=None)` to turn it off, at the cost of that safety.
- **Long numbers can still be misread.** Since version 1.4, very wide words are joined
  by character position, which fixed most added or dropped digits in runs such as
  `1111` (49 of 51 synthetic long numbers read exactly, compared with 37). Errors near
  the joins remain possible, so check long numbers before relying on them. Redaction is
  not affected.
- **IIIT-5K validation scores were much higher than the test scores.** A scored 95.0%
  on validation but 82.63% on test, ignoring case and punctuation, even though it was
  not trained further. docTR may have used some of these images for pretraining, or the
  test images may be harder. These results cannot show which. Pretraining overlap with
  CORD has not been ruled out either.
- **C scored slightly lower than A on the IIIT-5K test** (81.97% compared with 82.63%).
  It was chosen using validation data because this project focuses on financial text.
  Its validation results may be slightly too high, because its checkpoint was chosen
  using the same data.
- **Other financial documents have not been tested.** CORD contains receipts, and C was
  trained and tested on different pages from that dataset. The improvement may not
  apply to invoices, bank statements or other documents.
- **IIIT-5K's official splits probably share source images.** They share 509 filename
  prefixes, which cover 2,067 of the 3,000 test crops. Within those prefixes, no file
  number appears in both splits (for example, prefix 1099 has train files 1-4, 8-11 and
  15-18, and test files 5-7, 12-14 and 19-22), which suggests words from one image were
  divided between the splits. This is why results for unseen prefixes are included. Near-duplicates were
  not checked in general. The only pixel-identical images are two training crops with
  different prefixes (`1050_4` and `1053_4`), so a prefix is not a perfect source ID.
- **Handwriting has not been tested.** The rupee sign and scripts that do not use the
  Latin alphabet are not supported.
- **Random lines were added to some CORD training crops**, but their effect was not
  tested separately. They should not be credited for C's improvement.
- **Tesseract was not compared.** Its installation did not finish.
- The detector sometimes joins nearby words. For example, it joined "Total" and
  "1,250.50" in a white-on-black test image, although all the text was read and removed.
- Reading order can be wrong on tilted or multi-column pages. Inpainting can also damage
  nearby lines, logos and backgrounds.

**Next steps:** use a different detector to check for remaining text, improve sideways
text detection, restore table lines, and test other financial documents, handwriting
and Indian-language text.

## Project structure

```text
src/textrecognizer/         reusable engine
src/textrecognizer_cli/     command-line tool
src/textrecognizer_api/     FastAPI service
training/                   data checks, training, evaluation, export and benchmarks
models/                     ONNX models and their settings; one subfolder per extra mode
checkpoints/                selected PyTorch checkpoint
reports/                    results, training logs and lists of files in each split
tests/                      automated tests
samples/                    made-up sample invoice and the script that creates it
docs/                       architecture and change log
licenses/                   third-party licence text
tools/                      script that builds the submission ZIP
```

## Credits

See [third-party notices](docs/third_party.md) for the models, code, datasets and
licences used. An AI assistant, Claude, helped plan, write, test and review this
project.
