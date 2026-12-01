# Changes after the final test run

The system was frozen in Git as `v0.9-frozen` (commit `229d90c`) before the test sets
were used. The results in `reports/recognition_test.json` and
`reports/pipeline_test.json` are for that version. Git history is not included in the
submission ZIP, so these references are for the record.

Test results must not be used to tune the system. Later changes are listed here with
the reason for each change and the checks that were rerun.

| Change | Reason | Can it change engine results? | Checks |
|---|---|---|---|
| Added the final results, README, credits and packaging script | Documentation and packaging | No | Full test suite |
