# Results

Measured on December 27 and 28, 2026 at commit `5e3a4f6`, on a shared cloud machine: 4 cores of an
Intel Xeon with AVX-512, Ubuntu 24.04, GCC 13.3, PyTorch 2.16.0. Nothing else was running during
the benchmarks.

| ID | Result | Target | Command | Evidence |
|---|---|---|---|---|
| AC1 | **Pass.** Largest relative error against PyTorch: 5.3e-11, in cross-entropy. 500 random cases per operation, float64 | 1e-5 | `make test-full` | [grad_check.json](../results/grad_check.json) |
| AC2 | **Pass.** Largest error against finite differences: 1.3e-8, in `pow` | 1e-6 | `make test-full` | [grad_check.json](../results/grad_check.json) |
| AC3 | **Pass.** No findings from the address, undefined-behavior and thread sanitizers | Clean | `make sanitize`, also in CI | The `sanitize` job in CI |
| AC4 | **Pass.** 97.78%, 97.57% and 97.59% test accuracy after 5 epochs | 97% | `make mnist` | [mnist.json](../results/mnist.json) |
| AC5 | **Pass.** Largest gap to PyTorch's loss over 100 steps: 1.8e-15, for SGD, momentum and Adam | 1e-4 | `make test-full` | [loss_curve.json](../results/loss_curve.json) |
| AC6 | **Pass.** Memory grew by 0 KiB over 1,000 training steps | Flat, tested as under 2,048 KiB | `make test-full` | [memory.json](../results/memory.json) |
| AC7 | **Pass.** Every stage is faster than the one before, 535x in total. PyTorch is timed at the same thread counts | A measured gain per stage | `make bench` | [PERFORMANCE.md](PERFORMANCE.md) |
| M5 | **Pass.** The transformer reaches 1.70 nats per character on held-out text, the bigram table 2.48 | Beat the bigram table | `make chars` | [char_model.json](../results/char_model.json) |

## How the numbers are defined

- **Relative error** is the largest |ours - PyTorch's| / |PyTorch's| over all elements. For values
  below 1e-6 the error is divided by 1e-6 instead, because a sum that cancels to almost nothing has
  no meaningful relative error.
- **Finite differences** use central differences with a step of 1e-5. The error is divided by the
  largest gradient in the tensor, or by 1 if that is smaller.
- **The bigram table** counts which character follows which in the first 90% of the text, plus one
  for every pair. Both models are scored on the last 10%.

## Do the tests notice a bug?

Three bugs were added on purpose, one at a time, and removed again. Each made tests fail: a wrong
register in the matmul kernel (3 failures), ignoring in-place changes (5), and overwriting instead
of adding when an embedding row is used twice (2).
