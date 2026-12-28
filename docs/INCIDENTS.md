# Incidents

Real failures during the build, and the test that now catches each one.

| # | What happened | Cause | Caught by |
|---|---|---|---|
| 1 | The gradient of an empty slice raised "the target is an expanded view" | The check for stride 0 also ran on tensors without any elements, where strides mean nothing | `test_matches_pytorch[getitem]`, found by Hypothesis with a slice of length 0 |
| 2 | `x.reshape(2, 3)` from Python failed: only one tuple was accepted | The binding's argument annotation turned "any number of integers" into a single tuple | `test_matches_pytorch[reshape]` and `[expand]`, which call both libraries the same way |
| 3 | With 4 threads, a 128 x 128 product took 0.14 ms instead of 0.05 ms | The product was split at 1 million multiplications, where waking the threads costs more than it saves. The limit is now 4 million | The per-size table in `docs/PERFORMANCE.md`: the threaded row is never slower than the SIMD row |
| 4 | The first comparison with PyTorch showed Tiny Torch at 0.70 ms for 256 x 256 on 4 threads. The real time is 0.25 ms | PyTorch's threads keep spinning briefly after each call, and took processor time from the next measurement | `bench/compare_torch.py` pauses and warms up before every measurement |
