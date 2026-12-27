# Decisions

What was chosen, why, and how to undo it. Newest last.

| # | Decision | Why | To undo |
|---|---|---|---|
| 1 | An edge in the graph is a pointer to a node, with no output index | Every operation here has exactly one output, so the index would always be 0 | Add the index to `Node::parents` with the first operation that has two outputs |
| 2 | `Tensor.numpy()` returns a copy | A shared array could be written to from Python without the version counter noticing | Return a read-only view |
| 3 | In-place operations raise an error while gradients are tracked | Recording them needs a rewrite of the graph. Optimizers run under `no_grad()` anyway | Rebase the history of the changed tensor |
| 4 | A chain of nodes is freed with a loop, not by recursion | A graph of a few hundred thousand operations would overflow the stack | None needed |
