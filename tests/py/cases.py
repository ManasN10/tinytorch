"""Random inputs for every operation, used by both gradient suites.

Each case is a set of arrays and a function. The function only uses names that Tiny
Torch and PyTorch share, so the same code runs on both.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import tinytorch as tt
import torch
from hypothesis import strategies as st
from tinytorch import nn


@dataclass
class Case:
    arrays: list[np.ndarray]
    run: Callable[..., Any]
    note: str  # shown by Hypothesis when a case fails


Draw = Callable[[st.SearchStrategy], Any]
sizes = st.integers(0, 4)
shapes = st.lists(sizes, min_size=0, max_size=4).map(tuple)


def values(draw: Draw, shape: tuple[int, ...], smooth: bool) -> np.ndarray:
    """Random numbers. With `smooth`, no two are close and none is near 0, so that finite
    differences never step across the corner of relu or amax. Otherwise ties do occur."""
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    n = int(np.prod(shape))
    if smooth:
        return ((rng.permutation(n) - n / 2 + 0.25) * 0.03).reshape(shape)
    out = rng.normal(size=shape)
    return np.asarray(np.round(out, 1) if draw(st.booleans()) else out)


def broadcastable(draw: Draw) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Two shapes that broadcast, each possibly missing dimensions or having size 1."""
    full = draw(shapes)

    def shrink() -> tuple[int, ...]:
        kept = full[draw(st.integers(0, len(full))) :]
        return tuple(1 if draw(st.integers(0, 3)) == 0 else d for d in kept)

    return shrink(), shrink()


def layout(draw: Draw, ndim: int) -> Callable[[Any], Any]:
    """Maybe look at the input through a transpose, so kernels also see odd strides."""
    if ndim >= 2 and draw(st.booleans()):
        a, b = draw(st.integers(0, ndim - 1)), draw(st.integers(0, ndim - 1))
        return lambda x: x.transpose(a, b)
    return lambda x: x


def unary(fn: Callable[[Any], Any], positive: bool = False) -> Callable[[Draw, bool], Case]:
    def make(draw: Draw, smooth: bool) -> Case:
        x = values(draw, draw(shapes), smooth)
        view = layout(draw, x.ndim)
        x = np.asarray(np.abs(x) + 0.1) if positive else x
        return Case([x], lambda a: fn(view(a)), f"shape {x.shape}")

    return make


def binary(fn: Callable[[Any, Any], Any], nonzero: bool = False) -> Callable[[Draw, bool], Case]:
    def make(draw: Draw, smooth: bool) -> Case:
        sa, sb = broadcastable(draw)
        a, b = values(draw, sa, smooth), values(draw, sb, smooth)
        if nonzero:
            b = np.asarray(np.where(b < 0, b - 0.3, b + 0.3))
        return Case([a, b], fn, f"shapes {sa} and {sb}")

    return make


def reduction(name: str) -> Callable[[Draw, bool], Case]:
    def make(draw: Draw, smooth: bool) -> Case:
        shape = draw(shapes if name != "amax" else st.lists(st.integers(1, 4), max_size=4))
        x = values(draw, tuple(shape), smooth)
        view, keep = layout(draw, x.ndim), draw(st.booleans())
        dims = tuple(draw(st.sets(st.integers(0, x.ndim - 1), min_size=1))) if x.ndim else ()
        if not dims or draw(st.integers(0, 3)) == 0:
            return Case([x], lambda a: getattr(view(a), name)(), f"shape {x.shape}, all")
        dims = tuple(d - x.ndim if draw(st.booleans()) else d for d in dims)
        return Case(
            [x],
            lambda a: getattr(view(a), name)(dim=dims, keepdim=keep),
            f"shape {x.shape}, dim {dims}, keepdim {keep}",
        )

    return make


def transpose(draw: Draw, smooth: bool) -> Case:
    x = values(draw, tuple(draw(st.lists(sizes, min_size=1, max_size=4))), smooth)
    dims = draw(st.integers(-x.ndim, x.ndim - 1)), draw(st.integers(-x.ndim, x.ndim - 1))
    return Case([x], lambda a: a.transpose(*dims), f"shape {x.shape}, dims {dims}")


def expand(draw: Draw, smooth: bool) -> Case:
    target = tuple(draw(st.lists(sizes, min_size=1, max_size=4)))  # PyTorch refuses expand()
    kept = target[draw(st.integers(0, len(target))) :]
    x = values(draw, tuple(1 if draw(st.booleans()) else d for d in kept), smooth)
    return Case([x], lambda a: a.expand(*target), f"shape {x.shape} to {target}")


def getitem(draw: Draw, smooth: bool) -> Case:
    x = values(draw, tuple(draw(st.lists(st.integers(1, 5), min_size=1, max_size=4))), smooth)
    view = layout(draw, x.ndim)
    shape = view(torch.empty(x.shape)).shape
    key: list[Any] = []
    for d in shape[: draw(st.integers(1, x.ndim))]:
        if draw(st.booleans()):
            key.append(draw(st.integers(-d, d - 1)))
        else:
            ends = st.none() | st.integers(-d - 1, d + 1)
            key.append(slice(draw(ends), draw(ends), draw(st.integers(1, 3))))
    if draw(st.booleans()):
        key.append(...)
    return Case([x], lambda a: view(a)[tuple(key)], f"shape {tuple(shape)}, key {key}")


def reshape(draw: Draw, smooth: bool) -> Case:
    x = values(draw, draw(shapes), smooth)
    view = layout(draw, x.ndim)  # transposed inputs cannot always stay views
    rest, target = x.size, []
    while rest > 1 and draw(st.integers(0, 4)):
        d = draw(st.sampled_from([d for d in range(1, rest + 1) if rest % d == 0]))
        target.append(d)
        rest //= d
    target.append(-1 if x.size and draw(st.booleans()) else rest)
    return Case([x], lambda a: view(a).reshape(*target), f"shape {x.shape} to {target}")


def matmul(draw: Draw, smooth: bool) -> Case:
    batch_a, batch_b = broadcastable(draw)
    m, k, n = draw(sizes), draw(sizes), draw(sizes)
    a = values(draw, (*batch_a[-2:], m, k), smooth)
    b = values(draw, (*batch_b[-2:], n, k), smooth)
    return Case([a, b], lambda a, b: a @ b.transpose(-1, -2), f"shapes {a.shape}, {b.shape}.T")


def softmax(name: str) -> Callable[[Draw, bool], Case]:
    def make(draw: Draw, smooth: bool) -> Case:
        x = values(draw, tuple(draw(st.lists(sizes, min_size=1, max_size=4))), smooth)
        dim, scale = draw(st.integers(-x.ndim, x.ndim - 1)), draw(st.sampled_from([1.0, 5.0]))
        return Case([x * scale], lambda a: getattr(a, name)(dim), f"shape {x.shape}, dim {dim}")

    return make


def embedding(draw: Draw, smooth: bool) -> Case:
    weight = values(draw, (draw(st.integers(1, 5)), draw(sizes)), smooth)
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    rows = rng.integers(0, len(weight), draw(st.lists(sizes, max_size=3)))

    def run(w: Any) -> Any:
        if isinstance(w, tt.Tensor):
            return nn.embedding(w, rows)
        return torch.nn.functional.embedding(torch.as_tensor(rows), w)

    return Case([weight], run, f"weight {weight.shape}, rows {rows.shape}")


def cross_entropy(draw: Draw, smooth: bool) -> Case:
    x = values(draw, (draw(st.integers(1, 5)), draw(st.integers(1, 5))), smooth)
    view = layout(draw, 2)
    batch, classes = view(torch.empty(x.shape)).shape
    targets = np.random.default_rng(draw(st.integers(0, 2**32 - 1))).integers(0, classes, batch)

    def run(a: Any) -> Any:
        if isinstance(a, tt.Tensor):
            return nn.cross_entropy(view(a), targets)
        return torch.nn.functional.cross_entropy(view(a), torch.as_tensor(targets))

    return Case([x * 5], run, f"shape {x.shape}")


OPERATIONS: dict[str, Callable[[Draw, bool], Case]] = {
    "add": binary(lambda a, b: a + b),
    "sub": binary(lambda a, b: a - b),
    "mul": binary(lambda a, b: a * b),
    "div": binary(lambda a, b: a / b, nonzero=True),
    "same tensor twice": unary(lambda a: a * a + a),
    "number on either side": unary(lambda a: 2.0 - a * 3.0 + 1.0 / (a * a + 1.0)),
    "neg": unary(lambda a: -a),
    "exp": unary(lambda a: a.exp()),
    "log": unary(lambda a: a.log(), positive=True),
    "sqrt": unary(lambda a: a.sqrt(), positive=True),
    "tanh": unary(lambda a: a.tanh()),
    "sigmoid": unary(lambda a: a.sigmoid()),
    "relu": unary(lambda a: a.relu()),
    "pow 3": unary(lambda a: a**3),
    "pow 0": unary(lambda a: a**0),
    "pow -1.5": unary(lambda a: a**-1.5, positive=True),
    "sum": reduction("sum"),
    "mean": reduction("mean"),
    "amax": reduction("amax"),
    "transpose": transpose,
    "expand": expand,
    "getitem": getitem,
    "reshape": reshape,
    "matmul": matmul,
    "softmax": softmax("softmax"),
    "log_softmax": softmax("log_softmax"),
    "embedding": embedding,
    "cross_entropy": cross_entropy,
}
