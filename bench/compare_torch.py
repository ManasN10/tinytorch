"""Matrix multiply against PyTorch, float32, with the same number of threads on both sides."""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import tinytorch as tt
import torch

SIZES = (128, 256, 512, 1024)


def once(fn: Callable[[], Any], inner: int) -> float:
    # PyTorch's threads keep spinning for a moment after each call. Without this pause
    # they would take processor time from whichever library is measured next.
    time.sleep(0.05)
    fn()  # wake our own threads and fill the caches
    start = time.perf_counter()
    for _ in range(inner):
        fn()
    return (time.perf_counter() - start) / inner


def summary(seconds: list[float]) -> dict[str, float]:
    ms = [s * 1e3 for s in seconds]
    return {"median_ms": statistics.median(ms), "min_ms": min(ms), "max_ms": max(ms)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results/matmul_vs_torch.json"))
    args = parser.parse_args()

    rng = np.random.default_rng(0)
    rows = []
    for threads in sorted({1, tt.get_num_threads()}):
        tt.set_num_threads(threads)
        torch.set_num_threads(threads)
        for n in SIZES:
            a, b = (rng.normal(size=(n, n)).astype(np.float32) for _ in range(2))
            ours_a, ours_b = tt.tensor(a), tt.tensor(b)
            torch_a, torch_b = torch.from_numpy(a), torch.from_numpy(b)

            def ours(x: Any = ours_a, y: Any = ours_b) -> Any:
                return x @ y

            def theirs(x: Any = torch_a, y: Any = torch_b) -> Any:
                return x @ y

            inner = max(1, int(0.01 / once(ours, 3)))  # at least 10 ms per measurement
            once(theirs, 3)
            times: tuple[list[float], list[float]] = ([], [])
            for _ in range(args.runs):  # taking turns, so a slow spell hits both
                times[0].append(once(ours, inner))
                times[1].append(once(theirs, inner))
            row = {"n": n, "threads": threads}
            row |= {"tinytorch": summary(times[0]), "pytorch": summary(times[1])}
            rows.append(row)
            print(
                f"n={n:<5} threads={threads}  tinytorch {row['tinytorch']['median_ms']:8.3f} ms"
                f"   pytorch {row['pytorch']['median_ms']:8.3f} ms"
            )
    report = {"runs": args.runs, "torch_version": torch.__version__, "rows": rows}
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
