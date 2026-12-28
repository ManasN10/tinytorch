# Tiny Torch

**Can a neural-network library written from nothing match PyTorch's gradients exactly, and where
does its speed fall behind?**

Yes, down to rounding. The largest relative difference from PyTorch in any gradient was 5e-11,
across 24 operations and 500 random cases for each test. On speed it stays behind: multiplying two
1024 x 1024 matrices takes 1.6 times as long as PyTorch on one thread and 1.9 times on four.

- **97.6% to 97.8%** test accuracy on MNIST, over three seeds.
- **3,443 ms to 6.4 ms** for that matrix product, 535 times faster after four rounds of
  optimization, the last of them using four threads.
- **1.70 against 2.48** nats per character: a small transformer against a bigram table on text
  neither had seen. Lower is better.

The core is C++20 with no math library. PyTorch is used only in the tests and benchmarks.

```python
import tinytorch as tt
from tinytorch import nn, optim

model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
optimizer = optim.Adam(model.parameters(), lr=1e-3)

loss = nn.cross_entropy(model(tt.tensor(images)), labels)
loss.backward()
optimizer.step()
```

## How it fits together

```mermaid
flowchart TB
  PY["Python: nn, optim"] --> B["nanobind"] --> T["Tensor and operations"] --> S["Storage: shared memory, version counter"]
  T --> G["Graph of nodes"] --> BW["backward: each node once, gradients summed first"]
  T --> M["matmul: naive, reordered, blocked, SIMD, threaded"]
```

To read the code in an afternoon, take [`shape.h`](include/tt/shape.h), [`tensor.h`](include/tt/tensor.h)
and [`node.h`](include/tt/node.h) first, then [`autograd.cpp`](src/autograd.cpp), one file of
operations such as [`ops_binary.cpp`](src/ops_binary.cpp), and [`blocked.h`](src/matmul/blocked.h).

## Run it

You need [uv](https://docs.astral.sh/uv/) and a C++20 compiler (Xcode's command line tools, GCC 12
or Clang 16, or newer).

```sh
make setup    # virtual environment, tools and build
make verify   # formatting, lint, types, C++ and Python tests
make demo     # trains on 500 images in a few seconds and plots the loss
```

`make help` lists the rest, including `make mnist`, `make chars` and `make bench`.

## How sure is this

- **Gradients** are compared with PyTorch on random shapes, including empty, scalar, broadcast and
  transposed inputs. A second suite compares them with finite differences, so an error shared with
  PyTorch's conventions would also show.
- **Training** follows PyTorch from the same starting weights. Over 100 steps with SGD, momentum
  and Adam, the largest gap between the loss curves was 2e-15.
- **Memory** did not grow over 1,000 training steps, and address, undefined-behavior and thread
  sanitizers report nothing.
- **Timings** come from a shared cloud machine and will differ elsewhere. The ranges, hardware and
  flags are in [docs/PERFORMANCE.md](docs/PERFORMANCE.md), with the reason for each gain.
- **Limits:** CPU only, no convolutions, no second-order gradients, and in-place changes are
  refused while gradients are recorded.

Every acceptance check and the command behind it is in [docs/RESULTS.md](docs/RESULTS.md).

## What went wrong

- The gradient of an empty slice raised an error, because a check on memory layout also ran on
  tensors with no elements. A random test case found it.
- Using all threads made small matrix products slower than using one. Small products now stay on
  one thread.
- The first comparison with PyTorch made this library look far slower than it is. PyTorch's
  threads were still busy when the next measurement began, so there is now a pause before each one.

More in [docs/INCIDENTS.md](docs/INCIDENTS.md).

## What could come next

Convolutions, saving and loading models, and lazy execution that combines operations before
running them.

## Sources

- MNIST, by Yann LeCun, Corinna Cortes and Christopher Burges, from a public mirror
- Tiny Shakespeare, collected by Andrej Karpathy from the public-domain plays
- [PyTorch](https://pytorch.org), whose behavior and names this library follows. No PyTorch code
  was copied

## AI assistance

Built with help from Claude (Anthropic) via Claude Code; I reviewed, tested and verified the code and results.
