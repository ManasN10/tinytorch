# Tiny Torch: spec

> A small neural-network library built from nothing in C++, checked gradient by gradient against PyTorch.

**Project 12 of 30** · Data science and ML · Repo: `tinytorch` · Spec version 3, December 27, 2026

This file is the single source of truth for what to build and what "done" means. How it's built is in `ARCHITECTURE.md`.

## 1. Overview

Frameworks like PyTorch hide how training works: arrays that share memory, a graph that records every step, and gradients pushed backward through it. This project builds those parts from scratch, then uses PyTorch as the answer key for correctness and speed.

**The question:** can a library written from nothing match PyTorch's gradients exactly, and where does its speed fall behind?

**Output:** a Python-usable library that trains a real model, with a staged speed-up study.

**Audience:** ML systems and C++ recruiters.

## 2. Goals

- **G1.** Build tensors with shared memory, broadcasting and views.
- **G2.** Build automatic gradients that match PyTorch on random shapes.
- **G3.** Train an MNIST classifier and a small character model.
- **G4.** Speed up matrix multiply in stages, and explain each gain.
- **G5.** Keep it small enough to read in an afternoon.

## 3. Non-goals

- GPUs.
- Convolutions, unless everything else is done.
- Second-order gradients.
- Competing with PyTorch on speed.
- Using BLAS, Eigen or any math library in the core.

## 4. Deliverables

1. C++ core: storage, tensors, operations, autograd.
2. Python package with `nn` and `optim`.
3. Gradient test suite against PyTorch.
4. MNIST and character-model examples.
5. Performance report with a chart per optimization stage.

## 5. Acceptance criteria

The project is done when every row is true, with evidence in `docs/RESULTS.md`. Thresholds are targets to test against, not results. If one is missed, publish the measured value and the reason.

| ID | Must be true | How it is checked | Type |
|---|---|---|---|
| AC1 | Every operation's gradient matches PyTorch within 1e-5 relative error in float64, on random shapes | Hypothesis suite, 500 cases per operation | Build |
| AC2 | Gradients also match finite differences | Second test, on small tensors | Build |
| AC3 | Memory and undefined-behavior checks are clean | AddressSanitizer and UndefinedBehaviorSanitizer in CI, on Linux | Build |
| AC4 | MNIST passes 97% test accuracy | `examples/mnist_mlp.py`, three seeds | Build |
| AC5 | The loss curve tracks PyTorch from the same starting weights | Largest gap under 1e-4 for the first 100 steps in float64 | Build |
| AC6 | Memory use is flat across 1,000 training steps | Resident memory test | Build |
| AC7 | Each matrix-multiply stage has a measured gain, and the comparison with PyTorch uses the same thread count | Benchmark table with hardware named | Build |

## 6. Build plan

**Build this as fast as quality allows.** There's no deadline and no padding. It's ready when the rows in section 5 are met, whether that takes 30 minutes or two days, and nothing in section 5 gets cut to save time.

| Part | Estimate |
|---|---|
| Building, including tests and fixes | 1 to 1.25 hours |
| Runs unattended | 1 hour: full gradient suite and three MNIST runs |
| Owner's time | 15 minutes: reading the results |
| Ready to publish | About 2 hours |

These are estimates made before building. They leave out pauses for usage limits. Building and unattended runs overlap. Actual times go in `docs/PLAN.md`.

**Fastest order:** write the comparison tests against PyTorch first. Each operation is then finished the moment its test passes.

| ID | Milestone | Work | Done when |
|---|---|---|---|
| M0 | Smallest loop | Scalar-shaped tensors, add, multiply, backward, one Python binding | A two-variable example matches PyTorch |
| M1 | Tensors | Strides, views, broadcasting, element-wise operations, reductions | Values match NumPy on random shapes |
| M2 | Autograd | Graph, `unbroadcast`, gradient suite | AC1 and AC2 pass for all operations so far |
| M3 | Training | Matmul, cross-entropy, layers, optimizers, MNIST | AC3 to AC6 pass |
| M4 | Speed | Loop order, blocking, SIMD, threads | AC7 passes |
| M5 | Transformer | Embedding, layer norm, attention from existing operations | The character model beats a bigram baseline |
| M6 | **Publish** | README, final check from a fresh clone, tag `v1.0.0` | Every Build row has evidence, `make release-check` passes, and the owner makes the repo public |

**M0 is a gate.** M0 proves the C++ graph, the Python binding and the PyTorch comparison work together. Settle ownership here: run 10,000 steps and check that memory stays flat before adding operations.

## 7. Rules for data and claims

- PyTorch is used only in tests and benchmarks. The library must import without it.
- Report benchmarks with hardware, compiler, flags, thread count and spread.
- Don't quote a speed-up without the baseline beside it.

## 8. Changes from the original plan

| Plan said | Now | Why |
|---|---|---|
| pybind11 or nanobind | nanobind | Smaller and faster bindings, with the same style |
| `perf` profiling | `perf` in a Linux VM, Instruments on macOS | `perf` doesn't exist on macOS |
| Nodes hold parents | Same, plus in-place changes to a tensor needed for backward raise an error | Silent wrong gradients are the worst failure here |

## 9. Decisions open to the owner

None blocking.

## 10. Later versions

The project is complete without these. Each can be added at any time, in any order. `ARCHITECTURE.md` section 13 shows where each kind of change goes.

| Feature | What it adds | Where it plugs in |
|---|---|---|
| Convolutions | Image models | One new operation and layer |
| Saving models | Load and resume training | New module; tensors already know their shape |
| Lazy execution | Combines operations before running them | New layer above the current ops |
