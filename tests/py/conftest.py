"""Shared test settings, and a record of the largest gradient error seen per operation."""

import fcntl
import json
import os
from pathlib import Path
from typing import Any

from hypothesis import HealthCheck, settings

# `make verify` uses 50 random cases per operation, `make test-full` uses 500.
settings.register_profile(
    "tinytorch",
    max_examples=int(os.environ.get("TT_CASES", "50")),
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.load_profile("tinytorch")

worst: dict[str, dict[str, float]] = {}


def note_error(check: str, operation: str, error: float) -> None:
    per_check = worst.setdefault(check, {})
    per_check[operation] = max(per_check.get(operation, 0.0), error)


def merge_into_report(name: str, update: dict[str, Any]) -> None:
    """Adds to a file in TT_REPORT_DIR. Tests run in several processes, hence the lock."""
    folder = os.environ.get("TT_REPORT_DIR")
    if not folder or not update:
        return
    path = Path(folder) / name
    path.touch()
    with path.open("r+") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        report = json.loads(file.read() or "{}")
        for key, value in update.items():
            if isinstance(value, dict):
                report.setdefault(key, {}).update(value)
            else:
                report[key] = value
        file.seek(0)
        file.truncate()
        file.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


def pytest_sessionfinish() -> None:
    if worst:
        cases = {"cases_per_operation": int(os.environ.get("TT_CASES", "50"))}
        merge_into_report("grad_check.json", cases | worst)
