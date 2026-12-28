"""Fails if a measured number in README.md is not the one in results/, or if the AI
assistance note is not the last line."""

import json
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).parents[1]
NOTE_START = "Built with help from "


def load(name: str) -> Any:
    return json.loads((ROOT / "results" / name).read_text())


def expected() -> dict[str, str]:
    """Every measured number in the README, written the way it must appear there."""
    grads, chars, versus = (
        load("grad_check.json"),
        load("char_model.json"),
        load("matmul_vs_torch.json"),
    )
    scores = [run["test_accuracy"] for run in load("mnist.json")["runs"]]
    ms: dict[str, list[float]] = {}
    for run in load("matmul_stages.json")["benchmarks"]:
        stage, n = run["name"].split("/")[:2]
        if run["run_type"] == "iteration" and n == "1024":
            ms.setdefault(stage, []).append(run["real_time"])
    median = {stage: statistics.median(times) for stage, times in ms.items()}
    ratios = {
        (row["n"], row["threads"]): row["tinytorch"]["median_ms"] / row["pytorch"]["median_ms"]
        for row in versus["rows"]
    }
    threads = max(t for _, t in ratios)
    # "pow 3" and "pow 0" test one operation; two more entries test combinations of others.
    mixed = {"same tensor twice", "number on either side"}
    operations = {name.split()[0] for name in set(grads["pytorch"]) - mixed}
    gap = max(run["largest_gap"] for run in load("loss_curve.json").values())
    return {
        "operations": f"{len(operations)} operations",
        "cases": f"{grads['cases_per_operation']} random cases",
        "worst gradient error": f"{max(grads['pytorch'].values()):.0e}",
        "lowest accuracy": f"{min(scores):.1%}",
        "highest accuracy": f"{max(scores):.1%}",
        "loss curve gap": f"{gap:.0e}",
        "naive": f"{median['naive']:,.0f} ms",
        "threaded": f"{median['threaded']:.1f} ms",
        "gain": f"{median['naive'] / median['threaded']:,.0f} times",
        "against PyTorch, one thread": f"{ratios[1024, 1]:.1f} times",
        "against PyTorch, all threads": f"{ratios[1024, threads]:.1f} times",
        "character model": f"{chars['history'][-1]['held_out_loss']:.2f}",
        "bigram": f"{chars['bigram_loss']:.2f}",
    }


def main() -> None:
    readme = (ROOT / "README.md").read_text()
    facts = expected()
    missing = {name: text for name, text in facts.items() if text not in readme}
    for name, text in missing.items():
        print(f"README.md does not say '{text}' ({name})")
    lines = readme.rstrip("\n").split("\n")
    if not lines[-1].startswith(NOTE_START) or "## AI assistance" not in lines[-3:]:
        print("README.md must end with the AI assistance heading and note")
        missing["note"] = NOTE_START
    if missing:
        sys.exit(1)
    print(f"README.md agrees with results/ on {len(facts)} numbers")


if __name__ == "__main__":
    main()
