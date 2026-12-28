# Tiny Torch: architecture

> How `SPEC.md` gets built. If the two disagree, `SPEC.md` wins.

Versions were checked on December 27, 2026. Pin exact versions in the lockfile during setup, and use the newest patch release of the version shown.

## 1. System at a glance

```mermaid
flowchart TB
  PY[Python: nn, optim] --> B[nanobind] --> T[Tensor + ops] --> S[Storage]
  T --> G[Node graph] --> BW[backward]
  subgraph Tests only
    PT[PyTorch] -.compare.-> PY
  end
```

## 2. Tech stack

| Tool | Version | Job, and why this one |
|---|---|---|
| C++20, CMake | 3.28 or newer | Core library |
| nanobind | 3.1 | Python bindings |
| Python | 3.13 | User-facing layer |
| PyTorch | 2.16 | Answer key, tests only |
| Hypothesis, pytest | 6.x, 9.2 | Random shapes and gradient checks |
| GoogleTest | 1.18 | Core unit tests |
| Google Benchmark | Current | Micro-benchmarks |

## 3. Folder tree

```text
tinytorch/
  CMakeLists.txt  pyproject.toml  requirements-dev.txt
  include/tt/{storage,shape,tensor,node,ops,matmul,rng}.h
  src/{tensor,autograd,ops_unary,ops_binary,ops_reduce,ops_index,ops_loss,ops_matmul,rng,threads}.cpp
  src/matmul/{naive,reordered,blocked,simd,threaded}.cpp  src/matmul/{stages,blocked}.h
  python/tinytorch/{__init__,nn,optim,data}.py
  python/bindings.cpp
  tests/cpp/  tests/py/{cases,test_values,test_grads,test_views,test_graph,test_training,test_memory,test_examples}.py
  tests/fixtures/
  bench/{bench_matmul.cpp,compare_torch.py,context.py}
  scripts/{sanitize.sh,cache_misses.sh,performance_report.py,check_readme.py,release_check.sh}
  examples/{mnist_mlp,char_transformer}.py
```

Every repo also has `README.md`, `SPEC.md`, `ARCHITECTURE.md`, `Makefile`, `.env.example`, `.github/workflows/ci.yml`, and `docs/` with `PLAN.md`, `DECISIONS.md`, `INCIDENTS.md` and `RESULTS.md`.

## 4. Data and external services

| Source or service | Access | Limits and traps |
|---|---|---|
| MNIST | Public mirror, downloaded with a checksum | Keep out of git. A 500-image fixture goes in tests |
| Character text | A public-domain book | Commit a short sample only |

## 5. Schemas and interfaces

```cpp
struct Storage { std::unique_ptr<std::byte[]> data; size_t bytes; uint32_t version; };

class Tensor {                      // cheap to copy: a handle
  std::shared_ptr<TensorImpl> impl; // storage, shape, strides, offset, dtype,
};                                  // requires_grad, grad, grad_fn

struct Node {
  std::vector<std::shared_ptr<Node>> parents;  // every operation has one output
  virtual std::vector<Tensor> backward(const Tensor& grad_out) = 0;
};
```
Leaf tensors get an `AccumulateGrad` node that holds a weak pointer to the tensor. Data types: float32 and float64.

Python surface: `Tensor`, `no_grad()`, `nn.Module`, `Linear`, `LayerNorm`, `Embedding`, `cross_entropy`, `optim.SGD`, `optim.Adam`. Names follow PyTorch where they exist.

## 6. Core logic

**Views.** `transpose`, `slice`, `reshape` (when contiguous) and `expand` share storage. `reshape` copies when it must.

**Broadcasting.** NumPy rules. Backward calls `unbroadcast(grad, shape)`: sum over added leading axes, then over axes that were size 1.

**Backward.** Topological order from the output, visiting each node once. Gradients for a tensor used twice are summed before its own node runs. The graph is freed after use unless `retain_graph` is set.

**Ownership.** A node never holds its own output. If backward needs the output value, as `exp` does, save the storage without its graph link.

**Version check.** Saved tensors record their storage version. If it changed before backward, raise an error that names the operation.

**Stable math.** `cross_entropy` uses log-sum-exp in one operation.

**Matmul stages,** each selectable: naive `ijk`, reordered `ikj`, cache blocking with packing, compiler vectorization, then a thread pool over blocks.

## 7. Environment variables

"Human" means a person must create the value. Everything else has a working default in `.env.example`.

| Variable | Purpose | Who | Where it goes |
|---|---|---|---|
| `TT_NUM_THREADS` | Thread count | Default: physical cores | Shell |
| `TT_MATMUL` | `naive`, `reordered`, `blocked`, `simd`, `threaded` | Default `threaded` | Shell |

## 8. Commands

| Command | What it does |
|---|---|
| `make setup` | Virtual environment, build, hooks |
| `make verify` | Format, lint, C++ and Python tests with 50 random cases per operation |
| `make demo` | Train on the MNIST fixture for a few seconds and plot the loss |
| `make test-full` | 500 cases per operation, plus sanitizers |
| `make mnist` | Full MNIST run, three seeds |
| `make bench` | All matmul stages and the PyTorch comparison |
| `make release-check` | Fresh clone, full verify, README numbers against result files, AI assistance note, secrets scan |
| `make clean-data` | List downloaded and rebuilt data with sizes, then delete it. Results and fixtures stay |

## 9. Testing

- **Values** against NumPy, **gradients** against PyTorch, then finite differences.
- **Shapes** that break things: size 0, size 1, scalars, broadcasting on both sides, a tensor added to itself, slices of transposes.
- **Graph:** diamond shapes, reuse, `no_grad`, a second backward call, in-place change detection.
- **Memory:** AC6, plus a leak check for a graph that never runs backward.

## 10. Failure handling

| What goes wrong | What the system does |
|---|---|
| Shape mismatch | Error with both shapes and the operation name |
| In-place change after saving | Error, never a wrong gradient |
| NaN in training | Optional anomaly mode names the first operation that produced it |

## 11. Decisions already made

| Decision | Why | Reconsider when |
|---|---|---|
| Handle plus shared implementation | Same mental model as PyTorch, easy in Python |  |
| One class per operation | Easy to read and test alone |  |
| No BLAS | The speed study would be meaningless | After the study, as an optional stage |

## 12. Cost and limits

$0. Everything runs on a laptop. CI runs sanitizers on Linux.

Downloaded and rebuilt data stays in `data/`, out of git. `make clean-data` frees that space once the results are saved.

## 13. Extension points

New work goes through these, so what already works keeps working.

| To add | Do this | Keep stable |
|---|---|---|
| Operation | One class with forward and backward, plus one test line | The gradient suite must cover it |
| Matmul version | Add a file and a name | Same results as the naive version |
| Layer | Pure Python on existing operations | No PyTorch import |
