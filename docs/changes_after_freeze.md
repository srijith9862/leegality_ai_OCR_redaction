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

**Not changed, because each fix would change engine results** after the final test run:
joining very wide crops by position, tiling large pages automatically, exact reversal of
the detector's padding, dropping boxes that lie entirely in the padding, transparency
in 16-bit grayscale PNGs, and smaller margins for merged boxes. They are listed as known
limits in the README and the architecture guide.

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
