"""Values against NumPy, in both data types."""

from typing import Any

import numpy as np
import pytest
import tinytorch as tt
from cases import broadcastable, shapes, values
from hypothesis import given
from hypothesis import strategies as st
from tinytorch import nn

dtypes = st.sampled_from([np.float32, np.float64])


def close(ours: tt.Tensor, theirs: Any) -> None:
    expected = np.asarray(theirs)
    got = ours.numpy()
    assert got.dtype == expected.dtype
    assert got.shape == expected.shape
    single = got.dtype == np.float32
    np.testing.assert_allclose(
        got, expected, rtol=2e-5 if single else 1e-12, atol=1e-5 if single else 1e-12
    )


def make(draw: Any, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    return np.asarray(values(draw, shape, False), dtype)


@given(st.data(), dtypes)
def test_two_tensors(data: st.DataObject, dtype: Any) -> None:
    sa, sb = broadcastable(data.draw)
    a, b = make(data.draw, sa, dtype), make(data.draw, sb, dtype)
    x, y = (tt.tensor(v, dtype=tt.float32 if dtype == np.float32 else tt.float64) for v in (a, b))
    close(x + y, a + b)
    close(x - y, a - b)
    close(x * y, a * b)
    b = np.where(np.abs(b) < 0.5, dtype(0.5), b)
    close(x / tt.tensor(b, dtype=y.dtype), a / b)


@given(st.data(), dtypes)
def test_one_tensor(data: st.DataObject, dtype: Any) -> None:
    a = make(data.draw, data.draw(shapes), dtype)
    x = tt.tensor(a, dtype=tt.float32 if dtype == np.float32 else tt.float64)
    p = np.abs(a) + dtype(0.1)
    y = tt.tensor(p, dtype=x.dtype)
    close(x, a)
    close(-x, -a)
    close(x.exp(), np.exp(a))
    close(y.log(), np.log(p))
    close(y.sqrt(), np.sqrt(p))
    close(x.tanh(), np.tanh(a))
    close(x.sigmoid(), 1 / (1 + np.exp(-a)))
    close(x.relu(), np.maximum(a, 0))
    close(x**2, a**2)
    close(3 - x, 3 - a)


@given(st.data(), dtypes, st.booleans())
def test_reductions(data: st.DataObject, dtype: Any, keep: bool) -> None:
    shape = tuple(data.draw(st.lists(st.integers(1, 5), min_size=1, max_size=4)))
    a = make(data.draw, shape, dtype)
    x = tt.tensor(a, dtype=tt.float32 if dtype == np.float32 else tt.float64)
    dims = tuple(data.draw(st.sets(st.integers(0, a.ndim - 1), min_size=1)))
    close(x.sum(dims, keep), a.sum(dims, keepdims=keep))
    close(x.mean(dims, keep), a.mean(dims, keepdims=keep))
    close(x.amax(dims, keep), a.max(dims, keepdims=keep))
    close(x.sum(), a.sum())


@pytest.mark.parametrize("stage", ["naive", "reordered", "blocked", "simd", "threaded"])
@given(data=st.data(), dtype=dtypes)
def test_matmul_stages(stage: str, data: st.DataObject, dtype: Any) -> None:
    size = st.integers(1, 40) | st.integers(200, 300)  # beyond one block in every direction
    m, k, n = data.draw(size), data.draw(size), data.draw(size)
    rng = np.random.default_rng(data.draw(st.integers(0, 1000)))
    a, b = rng.normal(size=(m, k)).astype(dtype), rng.normal(size=(n, k)).astype(dtype)
    before = tt.get_matmul()
    tt.set_matmul(stage)
    try:
        kind = tt.float32 if dtype == np.float32 else tt.float64
        got = (tt.tensor(a, dtype=kind) @ tt.tensor(b, dtype=kind).transpose(0, 1)).numpy()
    finally:
        tt.set_matmul(before)
    np.testing.assert_allclose(got, a @ b.T, atol=1e-3 if dtype == np.float32 else 1e-11)


def test_empty_and_scalar() -> None:
    empty = tt.tensor(np.zeros((0, 3)))
    assert empty.sum().item() == 0
    assert np.isnan(empty.mean().item())
    assert (empty.transpose(0, 1) @ empty).numpy().tolist() == np.zeros((3, 3)).tolist()
    with pytest.raises(ValueError, match="amax: no maximum"):
        empty.amax()
    assert tt.tensor(2.5).shape == ()
    assert tt.tensor(2.5).item() == 2.5


def test_large_logits_stay_finite() -> None:
    logits = tt.tensor([[1000.0, 0.0], [-1000.0, 0.0]])
    assert nn.cross_entropy(logits, [0, 1]).item() == 0
    assert nn.cross_entropy(logits, [1, 0]).item() == 1000


def test_data_types() -> None:
    assert tt.tensor([1, 2]).dtype == tt.float32
    assert tt.tensor(np.ones(2)).dtype == tt.float64
    assert tt.tensor(np.ones(2), dtype=tt.float32).dtype == tt.float32
    with pytest.raises(ValueError, match="add: data types float32 and float64 differ"):
        tt.tensor([1.0]) + tt.tensor(np.ones(1))
    assert isinstance(np.ones(2) @ np.ones(2), float)
    with pytest.raises(TypeError):
        np.ones(2) + tt.tensor([1.0, 2.0])  # mixing with raw arrays is an error, not a surprise


@pytest.mark.parametrize(
    ("run", "message"),
    [
        (lambda a: a + tt.tensor(np.ones(2)), r"add: shapes \(4, 3\) and \(2\)"),
        (lambda a: a @ a, r"matmul: shapes \(4, 3\) and \(4, 3\)"),
        (lambda a: a.reshape(5, -1), r"reshape: shape \(4, 3\) does not fit into \(5, -1\)"),
        (lambda a: a.expand(4, 4), r"expand: shape \(4, 3\)"),
        (lambda a: a.sum(2), "sum: dimension 2 is out of range"),
        (lambda a: a.sum((0, -2)), "sum: a dimension is listed twice"),
        (lambda a: a.transpose(0, 5), "transpose: dimension 5"),
        (lambda a: a.item(), "item: needs exactly one element"),
        (lambda a: nn.cross_entropy(a, [0, 1]), "cross_entropy: needs logits"),
        (lambda a: nn.cross_entropy(a, [0, 1, 2, 3]), "target 3 is out of range"),
        (lambda a: nn.embedding(a, [4]), "embedding: row 4 is out of range"),
        (lambda a: a[::-1], "slice: the step must be at least 1"),
    ],
)
def test_errors_name_the_operation(run: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        run(tt.tensor(np.ones((4, 3))))


def test_seed_repeats() -> None:
    tt.manual_seed(3)
    first = tt.randn((100,)).numpy()
    tt.manual_seed(3)
    assert (tt.randn((100,)).numpy() == first).all()
    many = tt.randn((100_000,), tt.float64).numpy()
    assert abs(many.mean()) < 0.02
    assert abs(many.std() - 1) < 0.02
    flat = tt.rand((100_000,)).numpy()
    assert flat.min() >= 0
    assert flat.max() < 1
