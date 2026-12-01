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

**Engine comparison:** after the code fixes, the frozen and updated engines were run on
the same 15 CORD validation pages (351 words). Every word, box, confidence score
(rounded to 5 decimal places), warning, mask and redacted image was identical. Later
edits in the last row only changed comments and wording. The model files and engine
settings did not change. The final tests were not run again.

**Other checks:** 12 requests were sent to the API at the same time, using its default
limits. Nine succeeded and three returned `503`, as expected. A health check sent while
the API was busy took 0.02 seconds. README results were checked against the saved
reports.
