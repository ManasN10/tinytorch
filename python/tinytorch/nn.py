"""Layers. Plain Python on top of the operations, with PyTorch's names and defaults."""

import math
from collections.abc import Iterator
from typing import Any

import numpy as np

from . import _core
from ._core import DType, Tensor


def _integers(values: Any, what: str) -> np.ndarray:
    array = np.asarray(values)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{what} must be integers, got {array.dtype}")
    return np.asarray(array, dtype=np.int64, order="C")


def cross_entropy(logits: Tensor, targets: Any) -> Tensor:
    """Mean of -log softmax(logits)[target]. `targets` holds one class number per row."""
    return _core.cross_entropy(logits, _integers(targets, "targets"))


def embedding(weight: Tensor, rows: Any) -> Tensor:
    """Pick rows of a (count, width) weight. The result has shape rows.shape + (width,)."""
    return _core.embedding(weight, _integers(rows, "rows"))


class Module:
    """Finds its parameters by looking through its own attributes."""

    def __call__(self, x: Any) -> Tensor:
        return self.forward(x)

    def forward(self, x: Any) -> Tensor:
        raise NotImplementedError

    def named_parameters(self, prefix: str = "") -> Iterator[tuple[str, Tensor]]:
        def search(name: str, value: Any) -> Iterator[tuple[str, Tensor]]:
            if isinstance(value, Tensor):
                if value.requires_grad:
                    yield name, value
            elif isinstance(value, Module):
                yield from value.named_parameters(name + ".")
            elif isinstance(value, list | tuple):
                for i, item in enumerate(value):
                    yield from search(f"{name}.{i}", item)

        for name, value in vars(self).items():
            yield from search(prefix + name, value)

    def parameters(self) -> list[Tensor]:
        return [p for _, p in self.named_parameters()]


class Linear(Module):
    """y = x @ weight.T + bias"""

    def __init__(
        self, inputs: int, outputs: int, bias: bool = True, dtype: DType = DType.float32
    ) -> None:
        def initial(*shape: int) -> Tensor:  # uniform within 1 / sqrt(inputs)
            w = (_core.rand(shape, dtype) * 2.0 - 1.0) * (1.0 / math.sqrt(inputs))
            w.requires_grad = True
            return w

        self.weight = initial(outputs, inputs)
        self.bias = initial(outputs) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        y = x @ self.weight.transpose(0, 1)
        return y if self.bias is None else y + self.bias


class Embedding(Module):
    """A table with one learned vector per row number."""

    def __init__(self, count: int, width: int, dtype: DType = DType.float32) -> None:
        self.weight = _core.randn((count, width), dtype)
        self.weight.requires_grad = True

    def forward(self, x: Any) -> Tensor:
        return embedding(self.weight, x)


class LayerNorm(Module):
    """Brings the last dimension to mean 0 and variance 1, then scales and shifts it."""

    def __init__(self, width: int, eps: float = 1e-5, dtype: DType = DType.float32) -> None:
        self.eps = eps
        self.weight = _core.full((width,), 1.0, dtype)
        self.bias = _core.full((width,), 0.0, dtype)
        self.weight.requires_grad = True
        self.bias.requires_grad = True

    def forward(self, x: Tensor) -> Tensor:
        centered = x - x.mean(-1, keepdim=True)
        variance = (centered * centered).mean(-1, keepdim=True)
        return centered / (variance + self.eps).sqrt() * self.weight + self.bias


class ReLU(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.relu()


class Sequential(Module):
    def __init__(self, *layers: Module) -> None:
        self.layers = layers

    def forward(self, x: Any) -> Tensor:
        for layer in self.layers[:-1]:
            x = layer(x)
        return self.layers[-1](x)
