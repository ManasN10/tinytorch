"""Tiny Torch: tensors, automatic gradients and layers, built from nothing in C++."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from . import nn, optim
from ._core import (
    DType,
    Tensor,
    full,
    get_matmul,
    get_num_threads,
    grad_enabled,
    manual_seed,
    rand,
    randn,
    set_anomaly_mode,
    set_grad_enabled,
    set_matmul,
    set_num_threads,
)
from ._core import from_numpy as _from_numpy

float32 = DType.float32
float64 = DType.float64


def tensor(data: Any, dtype: DType | None = None, requires_grad: bool = False) -> Tensor:
    """Copy a number, a nested list or a NumPy array into a new Tensor.

    A float64 array stays float64. Everything else becomes float32 unless `dtype` says otherwise.
    """
    array = np.asarray(data)
    if dtype is None:
        keep = isinstance(data, np.ndarray | np.generic) and array.dtype == np.float64
        dtype = float64 if keep else float32
    # NumPy's "C" order keeps 0-dimensional arrays as they are; ascontiguousarray does not.
    array = np.asarray(array, dtype=np.float32 if dtype == float32 else np.float64, order="C")
    return _from_numpy(array, requires_grad)


@contextmanager
def no_grad() -> Iterator[None]:
    """Run a block of code without recording it for backward."""
    previous = grad_enabled()
    set_grad_enabled(False)
    try:
        yield
    finally:
        set_grad_enabled(previous)


def _repr(t: Tensor) -> str:
    grad = ", requires_grad=True" if t.requires_grad else ""
    return f"tensor({np.array2string(t.numpy(), precision=4)}{grad})"


Tensor.__repr__ = _repr  # type: ignore[method-assign, assignment]

__all__ = [
    "DType",
    "Tensor",
    "float32",
    "float64",
    "full",
    "get_matmul",
    "get_num_threads",
    "grad_enabled",
    "manual_seed",
    "nn",
    "no_grad",
    "optim",
    "rand",
    "randn",
    "set_anomaly_mode",
    "set_grad_enabled",
    "set_matmul",
    "set_num_threads",
    "tensor",
]
