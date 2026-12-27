# Plan and progress

Resume here: continue at the first unchecked item. Every step is pushed as soon as it works.

| Milestone | Estimate | Started (UTC) | Finished (UTC) |
|---|---|---|---|
| M0 to M6, building | 1 to 1.25 h | Dec 27, 23:38 | |

## M0 Smallest loop
- [x] Storage, tensor handle, graph, add and multiply, one binding
- [x] Two-variable example matches PyTorch
- [x] Gate: memory flat over 10,000 steps, including graphs that never run backward

## M1 Tensors
- [ ] Views, broadcasting, element-wise operations, reductions, in-place changes
- [ ] Values match NumPy on random shapes
- [ ] `make setup`, `make verify`, CI

## M2 Autograd
- [ ] Gradient suite against PyTorch (AC1) and finite differences (AC2)
- [ ] Graph tests: diamonds, reuse, `no_grad`, second backward, in-place detection

## M3 Training
- [ ] Matmul, cross-entropy, embedding, layers, optimizers
- [ ] Sanitizers (AC3), MNIST (AC4), loss curve against PyTorch (AC5), memory (AC6)

## M4 Speed
- [ ] Loop order, blocking, SIMD, threads
- [ ] Benchmarks, report and chart (AC7)

## M5 Transformer
- [ ] Character model beats a bigram baseline

## M6 Publish
- [ ] README, results, `make release-check` from a fresh clone
- [ ] Owner: review, confirm the README note, then tag `v1.0.0` and make the repo public
