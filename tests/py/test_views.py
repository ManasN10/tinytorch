"""Views share memory, and in-place changes show through them."""

import numpy as np
import pytest
import tinytorch as tt


def grid() -> tt.Tensor:
    return tt.tensor(np.arange(24.0).reshape(2, 3, 4))


def test_views_share_memory() -> None:
    x = grid()
    for view in (
        x.transpose(0, 2),
        x[1],
        x[:, 1:],
        x[..., ::2],
        x.expand(5, 2, 3, 4),
        x.reshape(6, 4),
        x.transpose(1, 2).reshape(1, 2, 4, 3),
        x.detach(),
    ):
        assert view.shares_memory_with(x)


def test_reshape_copies_only_when_it_must() -> None:
    x = grid()
    turned = x.transpose(0, 1)
    flat = turned.reshape(24)
    assert not flat.shares_memory_with(x)
    assert (flat.numpy() == np.arange(24.0).reshape(2, 3, 4).transpose(1, 0, 2).ravel()).all()
    assert x[:, :2].reshape(2, 8).shares_memory_with(x)
    assert not x[..., :2].reshape(12).shares_memory_with(x)


def test_change_through_a_view() -> None:
    x, expected = grid(), np.arange(24.0).reshape(2, 3, 4)
    x[1, :, ::2].mul_(10.0)
    expected[1, :, ::2] *= 10
    x.transpose(0, 2)[0].add_(tt.tensor(np.ones((3, 2))))
    expected[..., 0] += 1
    x[0].zero_()
    expected[0] = 0
    assert (x.numpy() == expected).all()


def test_overlapping_source_is_read_first() -> None:
    a = np.arange(9.0).reshape(3, 3)
    x = tt.tensor(a)
    x.add_(x.transpose(0, 1))
    assert (x.numpy() == a + a.T).all()


def test_expanded_view_cannot_be_written() -> None:
    with pytest.raises(ValueError, match="expanded view"):
        tt.tensor([1.0]).expand(3).add_(tt.tensor([1.0]))


def test_numpy_is_a_copy() -> None:
    x = tt.tensor([1.0, 2.0])
    x.numpy()[0] = 9
    assert x.numpy().tolist() == [1, 2]


def test_index_errors() -> None:
    x = grid()
    with pytest.raises(IndexError):
        x[2]
    with pytest.raises(IndexError):
        x[0, 0, 0, 0]
    with pytest.raises(TypeError):
        x[1.5]
