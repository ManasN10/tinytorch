# Decisions

What was chosen, why, and how to undo it. Newest last.

| # | Decision | Why | To undo |
|---|---|---|---|
| 1 | An edge in the graph is a pointer to a node, with no output index | Every operation here has exactly one output, so the index would always be 0 | Add the index to `Node::parents` with the first operation that has two outputs |
| 2 | `Tensor.numpy()` returns a copy | A shared array could be written to from Python without the version counter noticing | Return a read-only view |
| 3 | In-place operations raise an error while gradients are tracked | Recording them needs a rewrite of the graph. Optimizers run under `no_grad()` anyway | Rebase the history of the changed tensor |
| 4 | A chain of nodes is freed with a loop, not by recursion | A graph of a few hundred thousand operations would overflow the stack | None needed |
| 5 | Vector code uses the compiler's `vector_size` types, not intrinsics | The same kernel source runs on AVX-512, AVX2 and ARM | Replace `VectorOf` in `src/matmul/blocked.h` |
| 6 | The naive, reordered and blocked stages are compiled with auto-vectorization off | Otherwise the compiler adds SIMD to them, and stage 4 would show too small a gain | Remove `TT_SCALAR` from `CMakeLists.txt` |
| 7 | M1 and M2 were built together | The gradient tests also check values, so each operation was finished in one go | None needed |
| 8 | The character text is Tiny Shakespeare from GitHub | Project Gutenberg is not reachable from the build machine. The text is in the public domain | Change the address and checksum in `data.py` |
| 9 | Installed GoogleTest and Google Benchmark are used if found, otherwise downloaded | Works offline and on a new computer | Remove `FIND_PACKAGE_ARGS` |
| 10 | CI runs macOS only when started by hand | macOS minutes use up the free allowance ten times faster | Remove the `if` in `ci.yml` |
