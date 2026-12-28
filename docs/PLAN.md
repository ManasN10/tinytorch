# Plan and progress

Resume here: continue at the first unchecked item. Every step is pushed as soon as it works.

| Milestone | Estimate | Started (UTC) | Finished (UTC) |
|---|---|---|---|
| M0 to M6, building | 1 to 1.25 h | Dec 27, 23:38 | Dec 28, 00:11 |

## M0 Smallest loop
- [x] Storage, tensor handle, graph, add and multiply, one binding
- [x] Two-variable example matches PyTorch
- [x] Gate: memory flat over 10,000 steps, including graphs that never run backward

## M1 Tensors
- [x] Views, broadcasting, element-wise operations, reductions, in-place changes
- [x] Values match NumPy on random shapes
- [x] `make setup`, `make verify`, CI

## M2 Autograd
- [x] Gradient suite against PyTorch (AC1) and finite differences (AC2)
- [x] Graph tests: diamonds, reuse, `no_grad`, second backward, in-place detection

## M3 Training
- [x] Matmul, cross-entropy, embedding, layers, optimizers
- [x] Sanitizers (AC3), MNIST (AC4), loss curve against PyTorch (AC5), memory (AC6)

## M4 Speed
- [x] Loop order, blocking, SIMD, threads
- [x] Benchmarks, report and chart (AC7)

## M5 Transformer
- [x] Character model beats a bigram baseline

## M6 Publish
- [x] README, results, `make release-check` from a fresh clone
- [ ] Owner: review, confirm the README note, then tag `v1.0.0` and make the repo public
