"""How gradients travel: reuse, repeated backward calls, and errors instead of wrong results."""

import numpy as np
import pytest
import tinytorch as tt


def leaf(*values: float) -> tt.Tensor:
    return tt.tensor(np.array(values), requires_grad=True)


def test_diamond() -> None:
    x = leaf(3.0)
    a = x * 2.0
    b = a * a  # a is used three times, on paths of different length
    (b * a + a).backward()
    assert x.grad.item() == 3 * 6**2 * 2 + 2


def test_gradients_accumulate_until_cleared() -> None:
    x = leaf(1.0, 2.0)
    (x * 3.0).sum().backward()
    (x * 3.0).sum().backward()
    assert x.grad.numpy().tolist() == [6, 6]
    x.grad = None
    (x * 3.0).sum().backward()
    assert x.grad.numpy().tolist() == [3, 3]


def test_shared_gradient_is_not_shared_memory() -> None:
    x, y = leaf(1.0), leaf(1.0)
    (x + y).backward()
    x.grad.mul_(5.0)
    assert y.grad.item() == 1


def test_no_grad() -> None:
    x = leaf(1.0)
    with tt.no_grad():
        y = x * 2.0
    assert not y.requires_grad
    assert (x * 2.0).requires_grad
    with pytest.raises(RuntimeError, match="does not require a gradient"):
        y.backward()


def test_detach_stops_gradients() -> None:
    x = leaf(3.0)
    (x * x.detach()).backward()
    assert x.grad.item() == 3


def test_second_backward() -> None:
    x = leaf(2.0)
    y = x * x
    y.backward()
    with pytest.raises(RuntimeError, match="already freed"):
        y.backward()
    x.grad = None
    y = x * x
    y.backward(retain_graph=True)
    y.backward()
    assert x.grad.item() == 8


@pytest.mark.parametrize(
    ("operation", "run"),
    [
        ("mul", lambda x: x * x),
        ("log", lambda x: x.log()),
        ("matmul", lambda x: x.reshape(1, 2) @ x.reshape(2, 1)),
        ("amax", lambda x: x.amax()),
    ],
)
def test_change_after_saving_is_an_error(operation: str, run: object) -> None:
    x = leaf(1.0, 2.0)
    y = run(x)  # type: ignore[operator]
    x.detach().add_(tt.tensor(np.ones(2)))
    with pytest.raises(
        RuntimeError, match=f"{operation}: a tensor needed for backward was changed"
    ):
        y.sum().backward()


def test_changing_a_saved_output_is_an_error() -> None:
    y = leaf(1.0).exp()
    y.detach().zero_()
    with pytest.raises(RuntimeError, match="exp: a tensor needed for backward"):
        y.backward()


def test_harmless_change_is_allowed() -> None:
    x = leaf(1.0, 2.0)
    y = x + x  # add saves nothing
    x.detach().zero_()
    y.sum().backward()
    assert x.grad.numpy().tolist() == [2, 2]


def test_in_place_while_recording_is_an_error() -> None:
    x = leaf(1.0)
    with pytest.raises(RuntimeError, match="add_: in-place changes are not recorded"):
        x.add_(x)
    with pytest.raises(RuntimeError, match="add_: in-place changes are not recorded"):
        tt.tensor(np.ones(1)).add_(x)


def test_backward_needs_a_scalar_or_a_gradient() -> None:
    y = leaf(1.0, 2.0) * 2.0
    with pytest.raises(ValueError, match="one-element"):
        y.backward()
    with pytest.raises(ValueError, match="does not match"):
        y.backward(tt.tensor(np.ones(3)))


def test_requires_grad_only_on_leaves() -> None:
    with pytest.raises(RuntimeError, match="leaf"):
        (leaf(1.0) * 2.0).requires_grad = False


def test_anomaly_mode_names_the_operation() -> None:
    tt.set_anomaly_mode(True)
    try:
        with pytest.raises(RuntimeError, match="log: first NaN, in the forward pass"):
            leaf(-1.0).log().exp()
        root = leaf(0.0).sqrt()
        with pytest.raises(RuntimeError, match="sqrt: first NaN, in the backward pass"):
            root.backward(tt.tensor(np.zeros(1)))
    finally:
        tt.set_anomaly_mode(False)


def test_very_long_graph() -> None:
    x = leaf(1.0)
    y = x
    for _ in range(300_000):  # freeing this one node inside another would overflow the stack
        y = y + 1.0
    y.backward()
    assert x.grad.item() == 1
    y = x
    for _ in range(300_000):
        y = y + 1.0
    del y  # and the same without a backward pass
