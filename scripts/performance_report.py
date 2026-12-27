"""Turns the benchmark files in results/ into docs/PERFORMANCE.md and its chart."""

import json
import statistics
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parents[1]
STAGES = ("naive", "reordered", "blocked", "simd", "threaded")
BLUE, GRAY, INK, SOFT, GRID = "#257de0", "#9c9c9c", "#191919", "#666666", "#e4e4e4"


def load(name: str) -> Any:
    return json.loads((ROOT / "results" / name).read_text())


def stage_times() -> dict[tuple[str, int], list[float]]:
    """Milliseconds for every repetition, by stage and matrix size."""
    times: dict[tuple[str, int], list[float]] = {}
    for run in load("matmul_stages.json")["benchmarks"]:
        if run["run_type"] == "iteration":
            stage, n = run["name"].split("/")[:2]
            times.setdefault((stage, int(n)), []).append(run["real_time"])
    return times


def gflops(n: int, ms: float) -> float:
    return 2 * n**3 / ms / 1e6


def chart(times: dict[tuple[str, int], list[float]], sizes: list[int], path: Path) -> None:
    speed = {s: [gflops(n, statistics.median(times[s, n])) for n in sizes] for s in STAGES}
    titles = ("1 naive", "2 reordered", "3 blocked", "4 SIMD", "5 threaded")
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT})
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.6), sharey=True, layout="constrained")
    for i, (ax, stage) in enumerate(zip(axes, STAGES, strict=True)):
        x = range(len(sizes))
        if i:
            ax.plot(x, speed[STAGES[i - 1]], color=GRAY, linewidth=2, label="Stage before")
        ax.plot(
            x,
            speed[stage],
            color=BLUE,
            linewidth=2,
            marker="o",
            markersize=7,
            markeredgecolor="white",
            label="This stage",
        )
        ax.annotate(
            f"{speed[stage][-1]:.3g}",
            (len(sizes) - 1, speed[stage][-1]),
            xytext=(0, 9),
            textcoords="offset points",
            ha="center",
            color=INK,
        )
        ax.set_yscale("log")
        ax.set_ylim(0.3, 1000)
        ax.set_xlim(-0.4, len(sizes) - 0.5)
        ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
        ax.minorticks_off()
        ax.set_xticks(x, [str(n) for n in sizes])
        ax.set_title(titles[i], loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=SOFT)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Billion operations per second (log scale)")
    fig.supxlabel("Rows and columns of each matrix", fontsize=10, color=SOFT)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="outside upper right", ncols=2, frameon=False)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150)


def main() -> None:
    times, context, versus = stage_times(), load("bench_context.json"), load("matmul_vs_torch.json")
    misses = load("cache_misses.json")
    sizes = sorted({n for _, n in times})
    top = sizes[-1]
    median = {key: statistics.median(ms) for key, ms in times.items()}
    threads, repeats = context["threads"], len(times["naive", top])
    chart(times, sizes, ROOT / "docs/img/matmul_stages.png")

    rows = []
    for i, stage in enumerate(STAGES):
        ms = times[stage, top]
        gain = f"{median[STAGES[i - 1], top] / median[stage, top]:.1f}x" if i else "baseline"
        rows.append(
            f"| {stage} | {threads if stage == 'threaded' else 1} | {median[stage, top]:,.1f} | "
            f"{min(ms):,.1f} to {max(ms):,.1f} | {gflops(top, median[stage, top]):.1f} | {gain} | "
            f"{median['naive', top] / median[stage, top]:,.0f}x |"
        )
    by_size = [
        f"| {stage} | "
        + " | ".join(
            f"{median[stage, n]:,.3g}" if median[stage, n] < 100 else f"{median[stage, n]:,.0f}"
            for n in sizes
        )
        + " |"
        for stage in STAGES
    ]
    against = []
    for row in versus["rows"]:
        ours, theirs = row["tinytorch"], row["pytorch"]
        against.append(
            f"| {row['n']} | {row['threads']} | "
            f"{ours['median_ms']:.3f} ({ours['min_ms']:.3f} to {ours['max_ms']:.3f}) | "
            f"{theirs['median_ms']:.3f} ({theirs['min_ms']:.3f} to {theirs['max_ms']:.3f}) | "
            f"{ours['median_ms'] / theirs['median_ms']:.1f}x |"
        )
    n = misses["n"]
    l1 = {stage: found["l1_misses"] for stage, found in misses["stages"].items()}

    text = f"""# Performance

Written by `scripts/performance_report.py` from the files in `results/`. Do not edit by hand.
`make bench` measures everything again.

**Measured on:** {context["processor"]}, {context["system"]}{context["note"]}.
{context["compiler"]}, flags `{context["flags"]}`. All matrices are float32.

## Each stage of matrix multiply

![Speed of each stage by matrix size, next to the stage before it](img/matmul_stages.png)

Two {top} x {top} matrices, median of {repeats} runs. GFLOP/s is billions of operations per second:

| Stage | Threads | Median ms | Range ms | GFLOP/s | Gain over stage before | Gain over naive |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Median milliseconds at every size:

| Stage | {" | ".join(map(str, sizes))} |
|---|{"---|" * len(sizes)}
{chr(10).join(by_size)}

## Why each stage helps

1. **Naive** computes one output at a time and walks down a column of B. In memory, neighbors in
   a column are a whole row apart, so almost every step loads a new cache line. At {n} x {n} a
   cache simulator counts {l1["naive"] / n**3:.2f} L1 misses per multiplication.
2. **Reordered** swaps the two inner loops. The same multiplications now walk along rows, and one
   64-byte cache line serves 16 of them. L1 misses drop
   {l1["naive"] / l1["reordered"]:.0f}-fold, to {l1["reordered"] / n**3:.3f} per multiplication.
3. **Blocked** copies blocks of A and B into the order they are read, and keeps a 6-row tile of
   the result in registers for up to 256 steps. L1 misses fall another
   {l1["reordered"] / l1["blocked"]:.1f}-fold, and the result is no longer loaded and stored for
   every multiplication.
4. **SIMD** is the same code with a full vector register per operation instead of one number.
   Stages 1 to 3 are compiled with auto-vectorization off, so this gain is not hidden in them.
5. **Threaded** shares out blocks of rows. Products under 4 million multiplications stay on one
   thread, because waking the others costs more than it saves.

Cache misses come from Valgrind's simulator (`scripts/cache_misses.sh`), not from hardware
counters.

## Against PyTorch

PyTorch {versus["torch_version"]}, which uses a tuned math library. Both sides use the same number
of threads. Median of {versus["runs"]} runs, with the range in brackets:

| Size | Threads | Tiny Torch ms | PyTorch ms | Tiny Torch takes |
|---|---|---|---|---|
{chr(10).join(against)}
"""
    (ROOT / "docs/PERFORMANCE.md").write_text(text)
    print("wrote docs/PERFORMANCE.md")


if __name__ == "__main__":
    main()
