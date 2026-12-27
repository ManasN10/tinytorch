"""AC6: memory stays flat while training."""

import os
import subprocess
import sys

import numpy as np
import tinytorch as tt
from conftest import merge_into_report
from tinytorch import nn, optim

STEPS = 1000


def resident_kib() -> int:
    """Memory the process holds right now. (The standard library only offers the peak.)"""
    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True
    )
    return int(out.stdout)


def test_flat_over_training_steps() -> None:
    model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.LayerNorm(128), nn.Linear(128, 10))
    optimizer = optim.Adam(model.parameters())
    rng = np.random.default_rng(0)
    x, y = tt.tensor(rng.normal(size=(256, 64)), dtype=tt.float32), rng.integers(0, 10, 256)

    def step() -> None:
        optimizer.zero_grad()
        nn.cross_entropy(model(x), y).backward()
        optimizer.step()
        model(x)  # a graph that never runs backward

    for _ in range(100):  # let the allocator settle
        step()
    before = resident_kib()
    for _ in range(STEPS):
        step()
    grown = resident_kib() - before
    merge_into_report("memory.json", {"steps": STEPS, "before_kib": before, "grown_kib": grown})
    print(f"grew by {grown} KiB over {STEPS} steps, from {before} KiB")
    # One leaked activation per step (256 x 128 floats) would add 128,000 KiB.
    assert grown < 2048


def test_library_does_not_import_torch() -> None:
    code = "import tinytorch, sys; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
