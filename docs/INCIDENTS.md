# Incidents

Real failures during the build, and the test that now catches each one.

| # | What happened | Cause | Caught by |
|---|---|---|---|
| 1 | The gradient of an empty slice raised "the target is an expanded view" | The check for stride 0 also ran on tensors without any elements, where strides mean nothing | `test_matches_pytorch[getitem]`, found by Hypothesis with a slice of length 0 |
