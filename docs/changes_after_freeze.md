# Changes after the final test run

The system was frozen in Git as `v0.9-frozen` (commit `32dcd73`) before the test sets
were used. The results in `reports/recognition_test.json` and
`reports/pipeline_test.json` are for that version. Git history is not included in the
submission ZIP, so these references are for the record.

Test results must not be used to tune the system. Later changes are listed here with
the reason for each change and the checks that were rerun.

| Change | Reason | Can it change engine results? | Checks |
|---|---|---|---|
| Added the final results, README, credits and packaging script | Documentation and packaging | No | Full test suite |
| Both launchers now use Python's `-P` option. The Windows launcher no longer adds an empty entry to `PYTHONPATH` | Python could import, and run, files such as `json.py` from the current folder | No | New test using files with these names; folder with spaces and brackets |
| The CLI can print filenames that the output encoding does not support | Saving or piping the output could cause an error after both files had been created | No | New test; Hindi and Chinese filename |
| If one CLI output cannot be replaced, the other is restored | An open PNG could leave a new JSON file beside an old image | No | New test, with and without existing results |
| Added `ImageTooLargeError` | The API found this error by searching the message text | No | Engine and API tests |
| Added clearer errors for model files that cannot be read | The CLI said that it could not save the results | No | New test |
| ONNX export now needs a recogniser to be chosen | Exporting with the old defaults would replace C with A | No | Checked the command |
| Added tests for hidden PNG metadata and for reversed or read-only image arrays | These already worked, but were not tested | No | Test suite |
| Updated comments, report wording and one label in `redaction_comparison.json` | Removed references to a private schedule | No | No results changed |
| **Second review:** the CLI renames existing results to a hidden backup before replacing them, and renames them back if anything fails or Ctrl+C is pressed. If a backup cannot be put back, the error message says where it was kept | The earlier fix copied the old JSON back, so a second failure could leave it partly written. Ctrl+C could still leave a new JSON beside an old PNG | No | New tests: backup cannot be put back, Ctrl+C with and without existing results, saving twice |
| On Linux and macOS, CLI results get the usual file permissions, or keep those of the file they replace | Temporary files are created so that only their owner can read them, and the results kept this | No | New test. It runs only on Linux and macOS, so it has not been run yet |
| A read error that does not name a file now names the models folder | The message could say `model file None` | No | New test |
| `training.verify_onnx` checks against the checkpoint named in `models/config.json` by default, and has an `--output` option | Without options, it compared C with A, failed and replaced the saved report | No | New test; run with the default settings, which used C and passed |
| The launcher test uses the Python that runs the tests | It failed in correct installs without a `.venv` folder | No | Test suite |
| Added tests for the model checksum and settings checks | These safety checks were not tested | No | Test suite |

| **Full review** (engine, CLI and API, training): the CLI refuses read-only results or a folder at an output path before changing anything, reports a backup it cannot delete, uses shorter temporary names, flushes data to disk before renaming, and makes permissions best-effort | The rename-based save silently overwrote read-only results and left hidden copies of them, moved a folder aside, failed on the second save near the Windows path limit, and could fail on file systems without `chmod` | No | New tests; repeated by hand |
| Launchers use only their own `src` folder for `PYTHONPATH`, check the Python version, follow symbolic links (POSIX) and use the Windows `.venv` only in Git Bash. PowerShell users are told to use `.venv\Scripts\textrecognizer.exe` | With an inherited relative `PYTHONPATH`, Python could import files from the current folder. **From PowerShell, `&` in a filename passed to the `.cmd` launcher ran another command** (confirmed with `ver`); a batch file cannot prevent this | No | New tests; hostile filenames and `PYTHONPATH` tried by hand |
| API: limits are applied in middleware before the upload is read; stalled uploads get `408`; at most 32 connections; pixel limit 25 million; clients that left are skipped; JSON is built in the worker thread; `no-store`; host names checked when listening locally; `Retry-After` 30 s | A busy server still received whole uploads, slow uploads were never stopped, and a large image held up every request | No | New tests, including requests sent directly to the app |
| `opencv-python-headless` for the smaller installation; PyTorch installed from its own index in a separate step; version 1.3.0; `TEXTRECOGNIZER_MODELS` for the CLI | `opencv-python` needs graphics libraries that minimal Linux systems lack; one requirements file mixed two package indexes; the version still said 0.1.0 | No | Clean installs |
| ZIP builder: checks `C.pt` against a checksum now stored in `models/config.json`, searches compressed PNG text and checkpoint entries, handles files that are not UTF-8, blocks `.env` and key files, and writes `.cmd` files with Windows line endings | `.env` files were not blocked, and compressed content was not searched | No | New tests |
| Engine: model bytes are checked and loaded in one read; model input and output sizes are checked at load; a `TextRecogniser` interface; PNG size read from the header without a process-wide warning filter; a memory error is no longer reported as an invalid PNG; optional `idle_spinning=False`, used by the API | A mismatched model would fail later with an unclear error; the warning filter was not thread-safe | No | Engine comparison below |
| Training: `evaluate` records the selection rule's decision and paired differences from A, saves per-word predictions (without labels) to `outputs/`, takes the PyTorch model's settings from the model itself, and refuses to replace a test report; `evaluate_pipeline` refuses too; `train --time-only` saves nothing; `stopped_early` is only true for a real early stop | The decision was a manual step; a rerun could overwrite the single test run; `training_C.json` says `stopped_early: true` although C ran all updates (left as produced) | No | Validation rerun: every saved number in `recognition_val.json` reproduced exactly |
| README and guides: how C's margin was met, paired validation gain over A, the definition of "amounts", benchmark details, the IIIT-5K prefix evidence, and new known limits (long numbers with repeated digits, small text on very large pages) | Review findings; claims checked again before writing | No | Each new number was measured or recomputed |

**Not changed in version 1.3, because each fix would change engine results** after the
final test run: joining very wide crops by position, tiling large pages automatically,
exact reversal of the detector's padding, dropping boxes that lie entirely in the
padding, transparency in 16-bit grayscale PNGs, and smaller margins for merged boxes.
They were made in version 1.4, below, after the project owner decided to change results
on the main branch.

**Engine comparison (full review):** the engine at `v0.9-frozen` and the updated engine
were run on the first 15 CORD validation pages (318 words). Every word, box, confidence
score (5 decimal places), warning, mask and redacted image was identical.

**Engine comparison:** after the code fixes, the frozen and updated engines were run on
the same 15 CORD validation pages (351 words). Every word, box, confidence score
(rounded to 5 decimal places), warning, mask and redacted image was identical. Later
edits in the last row only changed comments and wording. The model files and engine
settings did not change. The final tests were not run again.

The second review changed only the CLI's file saving, one error message, the ONNX check
script and the tests. The CLI's JSON and redacted PNG for `samples/invoice.png` were
byte-for-byte identical before and after these changes.

**Other checks:** 12 requests were sent to the API at the same time, using its default
limits. Nine succeeded and three returned `503`, as expected. A health check sent while
the API was busy took 0.02 seconds. README results were checked against the saved
reports.

## Version 1.4: changes that alter results

The project owner decided to make the result-changing fixes on the main branch. **The
final test results in the README describe the engine up to version 1.3.** The test sets
were not used again. Version 1.4 was checked on validation data and synthetic images
only, against version 1.3 on the same data.

| Change | Reason | Checks on validation data |
|---|---|---|
| Very wide words are joined by where each character was read | Joining by matching text added or dropped a digit in runs such as `1111` | Synthetic long numbers: 41 to 67 of 76 read exactly (used to choose the duplicate distance, 0.5), and 37 to 49 of 51 on a separate held-out set with other strings and fonts. Validation word crops: identical scores (only 2 crops are that wide) |
| The detector's padding is removed exactly, and boxes only in the padding are dropped | The old mapping assumed exact centring and could be off by up to one input pixel | Full pages below |
| A transparent colour in 16-bit grayscale PNGs becomes white | It became black | New test |
| A box's margin is based on at most 3 times the page's median box size | Boxes that joined a block of text got very large margins | Full pages below |
| Pages longer than 2048 pixels are also checked in tiles, before redaction and in repeat checks | Small or thin text on large pages could stay visible with no warning | On the 15 large validation pages: words not fully covered 1 to 0, one more warning, median time 8.3 to 19.1 seconds. A rule based on the size of the text found was tried and rejected: it would not have tiled a 6300 x 6000 test page whose thin digits tiles do find |
| Images under 32 pixels skip the extra views | They cannot hold text the normal check misses | New test |
| OpenVINO runs the models when installed (now in the requirements) | About 30% faster for the detector on the test laptop | All 2,386 validation word crops read identically; full-page results identical to ONNX Runtime |

**Full pages (100 CORD validation pages):**

| Measure | Version 1.3 | Version 1.4 |
|---|---:|---:|
| Finding words: precision / recall | 86.46% / 96.43% | 86.57% / 96.43% |
| Finding and reading exact text: precision / recall | 82.40% / 91.90% | 82.46% / 91.86% |
| Labelled words not fully covered | 3 of 2,186 | 2 of 2,186 |
| Mean page area masked | 12.70% | 12.61% |
| Pages with a warning | 3 | 3 |
| Seconds per page, median / 95th percentile (OpenVINO for 1.4) | 5.58 / 9.73 | 4.81 / 16.84 |

The 95th percentile is slower because large pages are now checked in tiles. Other jobs
were running during some of these timings, so they are approximate.

**Other version 1.4 changes, which do not change results:** model settings in
`RuntimeOptions` (backend, threads, idle spinning, memory arena, ONNX Runtime
providers); each model file read and checked once; a `POST /v1/redact` endpoint that
returns the PNG as raw bytes; several images per CLI run; OpenCV threads matched to the
engine in the API; OpenCV chosen through package extras, so `pip check` passes; one
version number, in the package; the CLI's safe saving in its own module; a public
inference function for the recogniser, so training no longer overrides a private method;
training paths relative to the project folder; more tests (damaged PNGs, the ZIP
builder end to end, API load, a real training step and more); ruff and mypy; a
`uv.lock`; and a GitHub Actions workflow. Formatting with ruff rewrapped one line in `training/metrics.py`, the selection rule committed before training; its logic did not change (`git diff v1.3 v1.4 -- training/metrics.py`).

Measured and not done: running the first three detector passes as one batch was slower
(2.95 against 2.71 seconds for three runs). Inpainting only around the mask took 130
instead of 141 ms on a page, and the steps that shrinking first would speed up (the
padding colour and border) take about 3 ms per page, so neither was worth the change.

**Alternatives tested and not adopted** (all on this laptop, validation data only):

| Option | Result | Decision |
|---|---|---|
| OpenVINO instead of ONNX Runtime | Detector 993 against 1,410 ms, recogniser 52.6 against 62.8 ms; identical validation results | **Adopted**, used when installed |
| docTR `fast_small` and `fast_tiny` detectors | Detection precision 76.3% and 76.1% against 86.6%; 5 words not fully covered against 2, and 1 to 2 words untouched; median page 4 to 10% faster | Not adopted: redaction got worse |
| LaMa inpainting (Carve/LaMa-ONNX, 208 MB) | About 65 times slower than Telea (147 against 2.3 seconds for 6 pages); afterwards the detector still found 12 text-like regions on 3 pages, against none after Telea, and faint coloured traces were visible | Not adopted |
| PP-OCRv6 small and PP-OCRv5 recognisers (RapidOCR 3.10) | CORD exact match 96.16% and 94.05% against 97.39% for C; IIIT-5K, ignoring case and punctuation, 98.5% and 97.0% against 95.0% (these models were trained on very large data that may include IIIT-5K) | Not adopted: worse on receipts, and a different input size, character set and decoder. RapidOCR's Devanagari model is a possible route for Indian text |
| OnnxTR (docTR on ONNX Runtime) | Reading only: 0.88 against 0.99 seconds per page with ONNX Runtime; this engine with OpenVINO is faster than both | Not adopted: it would replace tested code for no gain over OpenVINO |
| uv | `uv.lock` pins the same versions as `requirements.txt`, with hashes; an install from it passed the tests | **Adopted**, alongside pip |


## Version 1.5: optional modes and worker processes

The default models and results are unchanged. Everything below used validation data
only; the IIIT-5K test word images were used once, for the IIIT-5K detector's final
check (`reports/detector_crops_test.json`).

- **Two optional modes**, chosen with `--mode` or `TEXTRECOGNIZER_MODE`:
  `iiit5k-recogniser` (pretrained detector with B) and `iiit5k-both` (a detector
  trained on IIIT-5K word images, with B). The comparison is in the README's
  [Modes](../README.md#modes) section and `reports/modes_val.json`. The default mode
  scored best on the CORD validation pages (86.91% F1 for words found and read exactly,
  against 83.25% and 44.15%), so it stays the default.
- **The IIIT-5K detector** was trained from docTR's pretrained detector, with early
  stopping on validation word images. On the IIIT-5K test word images it found 89.17%
  of words, against 4.57% for the pretrained detector, but with about 8 boxes per word.
  On CORD pages it masked 97.66% of each page on average, so it is not the default.
- **Worker processes:** `--workers N` in the CLI and the API runs N processes, each with
  its own models, and shares the CPU threads between them (`threads_per_worker`).
  On the 4-core test laptop it was not faster: 8 copies of the sample invoice took
  176 s with 1 worker and 269 s with 8, and a repeat with 1 worker took 324 s, so these
  timings are unreliable. The default stays 1.
- **Removed:** keeping the previous file's permissions when the CLI replaces a result.
  It worked only on Linux and macOS, and its test ran only there. New results still get
  the usual permissions for a new file on every system.
- `training/evaluate_pipeline.py` was split into functions that score one page, so the
  mode comparison can score pages in parallel. Its report format did not change.
