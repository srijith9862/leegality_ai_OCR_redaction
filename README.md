# Text Recognizer

Reads the text in a PNG and creates a copy with the detected text removed. It runs on
CPU only. The engine is a reusable library with a separate command-line tool and
FastAPI service.

![The sample invoice before and after redaction](docs/before_after.png)

*This is a made-up sample. All 27 words were read correctly and removed. Redaction also
removed a small part of the table line under "Qty".*

> **Redaction is not guaranteed to be complete.** In a visual check of 20 validation
> pages, 3 still showed parts of letters or words, with **no warnings**. A person must
> check sensitive documents before they are shared.

## Results

Settings and models were chosen using validation data. The code was then frozen
(`v0.9-frozen`) before the full test sets were used **once**. No settings were changed
because of the test results. Any later fixes are listed in
[the change log](docs/changes_after_freeze.md).

### Reading words (final test)

| Model | Training data | CORD exact match | CORD amounts | IIIT-5K\* | IIIT-5K unseen prefixes\* |
|---|---|---:|---:|---:|---:|
| A | Pretrained; not trained further | 93.72% | 94.08% | **82.63%** | **72.45%** |
| B | IIIT-5K with its original labels | 88.50% | 87.68% | 79.80% | 67.63% |
| **C (used)** | Filtered IIIT-5K + CORD receipts | **95.46%** | **95.52%** | 81.97% | 71.60% |

\* Ignores letter case and punctuation. These results cover all 3,000 test crops, and
the 933 whose filename prefix is not in the official training split.

More results for C, using exact text unless stated otherwise:

| Test set | Exact match (95% interval) | Precision\*\* | Recall\*\* | Mean edit distance | Character error rate |
|---|---:|---:|---:|---:|---:|
| CORD, 2,356 words | 95.46% (94.15-96.59) | 98.86% | 98.83% | 0.060 | 1.25% |
| IIIT-5K, 3,000 words | 71.80% (68.93-74.44) | 90.76% | 91.07% | 0.584 | 11.47% |

\*\* Character precision and recall, after matching each prediction to its label.
IIIT-5K labels leave out visible punctuation, so exact-text results can mark correct
punctuation as an error. Spaces are ignored because the model cannot produce them.

A and C's CORD intervals overlap (A: 92.15-95.24%). C scored higher, but these results
do not prove that the difference would appear on other data.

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

CORD does not label all visible text. This can make precision look too low, and the
redaction results cannot show missed text that has no label. "Fully covered" means at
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
  5.16 s with 4. The engine uses up to 4 threads by default.
- **Throughput:** 0.18 full pages per second, with 4 threads.
- **Load time and memory:** models load in about 0.2 s. Peak memory was about 1.2 GB for
  the engine, including the test images. These results are for the ONNX engine.
- **Model sizes:** the detector is 42.3 MB and the recogniser is 18.1 MB.
- **INT8 was not used.** Dynamic INT8 was only 4% faster for the recogniser with 4
  threads (42.0 ms compared with 43.9 ms). It also lowered validation exact match by
  0.32 percentage points on CORD and 0.50 on IIIT-5K. It failed both the speed rule
  (at least 15% faster) and accuracy rule (no more than a 0.30-point drop).

Redaction uses most of the full-page time. The detector runs three times to find text
for redaction, then at least once more to check the result. Detailed results are in
[`reports/`](reports/).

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
   and punctuation, limits losses on receipts and amounts, and requires a clear gain
   over A.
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
```

**Linux or macOS:**

```sh
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements-inference.txt
chmod +x textrecognizer
```

This installs only what is needed to use the engine, CLI and API. To run every test, or
to train, evaluate or export models, install `requirements.txt` instead. It also
includes PyTorch, docTR and the test packages.

The models are included. Once the packages are installed, the engine, CLI and API work
offline. The Unix launcher works in Git Bash on Windows, but **has not been tested on
Linux or macOS**.

## Use the command-line tool

**Windows:**

```powershell
.\textrecognizer.cmd samples\invoice.png
```

**Linux, macOS or Git Bash:**

```sh
./textrecognizer samples/invoice.png
```

On Windows, include `.cmd` because the Unix launcher has the same base name. In Command
Prompt, put quotes around filenames that contain special characters such as `&`.

This creates two files beside the image, replacing any existing files with these names:

- `invoice_text.json`: the words and their boxes. If no words are read, it contains `[]`.
- `invoice_redacted.png`: the redacted image, with the same dimensions as the original.

```json
[{"word": "Sample", "bounding_box": [75, 77, 120, 250]},
 {"word": "Invoice", "bounding_box": [76, 273, 113, 440]}]
```

Boxes use whole pixels in this order: `top, left, bottom, right`. Bottom and right are
exclusive. Warnings and errors go to stderr. Exit codes are `0` for success, `1` for a
model or file-writing error, and `2` for invalid input or incorrect usage. If either file
cannot be saved, for example because it is open in another program, any existing results
are left as they were.

Use `--models FOLDER` to load models from another folder. The folder must contain both
ONNX models and their matching `config.json`.

## Use the API

Start the server:

**Windows (PowerShell):**

```powershell
$env:PYTHONPATH = "src"; .\.venv\Scripts\python.exe -m textrecognizer_api
```

**Linux or macOS:**

```sh
PYTHONPATH=src ./.venv/bin/python -m textrecognizer_api
```

In another terminal, send an image. On Windows PowerShell, use `curl.exe`:

```powershell
curl.exe -F "image=@samples/invoice.png;type=image/png" http://127.0.0.1:8000/v1/process
```

On Linux or macOS, use `curl` with the same options.

| Endpoint | Response |
|---|---|
| `POST /v1/process` | `words`, `warnings` and `redacted_image_base64` (a PNG encoded as base64) |
| `GET /health` | `{"status": "ready"}` when the models are loaded |
| `GET /docs` | Interactive API guide; needs internet access to load the page's scripts |

| Error code | Meaning |
|---|---|
| `400` | The image is not a valid PNG, or the upload is invalid |
| `413` | The file is over 20 MB, or the image has more than 40 million pixels |
| `422` | The `image` field is missing or is not a file |
| `503` | The server is busy; try again after the time in `Retry-After` |

Use `--host` and `--port` to change the address, or set `TEXTRECOGNIZER_MODELS` to use
another model folder. **The API has no authentication.** It only accepts connections
from the same computer by default. Add authentication, HTTPS and rate limits before
making it available to others.

## Use the library

Install the package with
`python -m pip install --no-deps -e .`, or add `src` to `PYTHONPATH`. Use the Python
from `.venv`. The editable install may need internet access to download its build tools.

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

Grayscale, scaling and sharpening are available, but off by default. The
[architecture guide](docs/architecture.md#optional-preprocessing) explains how to use
them and add other steps.

## Test

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

On Linux or macOS, use `./.venv/bin/python` instead. With the smaller installation,
tests that need extra packages are skipped.

## Train and reproduce the results

Install `requirements.txt` first. The datasets are not included. Follow the
[data report](reports/data_report.md) to download them, put them in the correct
folders and check their checksums.

The commands below use `python`, so activate `.venv` first or use its full path. Run
them from this folder. **They overwrite files in `reports/`, `checkpoints/` and
`models/`, so work in a copy of this folder.** PyTorch and other library versions can
cause small differences. The first model export downloads docTR's pretrained weights.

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

# 5. After all choices are final, use the test sets
python -m training.evaluate --split test --final-test --model B=checkpoints/B.pt --model C=checkpoints/C.pt
python -m training.evaluate_pipeline --split test --final-test
```

`training.compare_engine` compares the engine with docTR. The included results use A,
before C was chosen. To reproduce them, export A with
`python -m training.export_onnx --pretrained-recogniser`, then run
`python -m training.compare_engine --pages 100`. Then repeat step 3 to use C again. The selected checkpoint, `checkpoints/C.pt`, is included. B's checkpoint is not, so
train B again before running commands that use it.

Training on the test laptop took 11 minutes for B and 23 minutes for C, including
validation. B stopped early. The settings, training history and selected updates are in
`reports/training_B.json` and `reports/training_C.json`.

## Limitations

- **Redaction can miss text.** The remaining text found in the visual check was sideways
  or cut off by an edge. Repeat checks use the same detector and can miss the same text,
  so **no warning does not mean the image is safe to share**.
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
- **IIIT-5K's official splits may share source images.** They share 509 filename
  prefixes, which cover 2,067 of the 3,000 test crops. This is why results for unseen
  prefixes are included. Near-duplicate images were not checked.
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
models/                     ONNX models and their settings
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
