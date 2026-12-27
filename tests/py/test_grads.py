"""AC1 and AC2: gradients against PyTorch, then against finite differences."""

import numpy as np
import pytest
import tinytorch as tt
import torch
from cases import OPERATIONS, Case
from conftest import note_error
from hypothesis import given, note
from hypothesis import strategies as st


def relative_error(ours: np.ndarray, theirs: np.ndarray) -> float:
    """Largest |ours - theirs| / |theirs|. Below 1e-6 the error counts as absolute, because
    a sum that cancels to almost nothing has no meaningful relative error."""
    assert ours.shape == theirs.shape
    if ours.size == 0:
        return 0.0
    same = (ours == theirs) | (np.isnan(ours) & np.isnan(theirs))
    error = np.abs(ours - theirs) / np.maximum(np.abs(theirs), 1e-6)
    return float(np.where(same, 0.0, error).max())


def run_ours(case: Case, seed: int) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    inputs = [tt.tensor(a, requires_grad=True) for a in case.arrays]
    out = case.run(*inputs)
    push = np.random.default_rng(seed).normal(size=out.shape)
    out.backward(tt.tensor(np.asarray(push)))
    return out.numpy(), push, [x.grad.numpy() for x in inputs]


@pytest.mark.parametrize("name", OPERATIONS)
@given(data=st.data())
def test_matches_pytorch(name: str, data: st.DataObject) -> None:
    case = OPERATIONS[name](data.draw, False)
    note(case.note)
    value, push, grads = run_ours(case, data.draw(st.integers(0, 1000)))

    inputs = [torch.tensor(a, requires_grad=True) for a in case.arrays]
    out = case.run(*inputs)
    out.backward(torch.as_tensor(push))

    assert relative_error(value, out.detach().numpy()) < 1e-10
    for ours, theirs in zip(grads, inputs, strict=True):
        error = relative_error(ours, theirs.grad.numpy())
        note_error("pytorch", name, error)
        assert error < 1e-5


@pytest.mark.parametrize("name", OPERATIONS)
@given(data=st.data())
def test_matches_finite_differences(name: str, data: st.DataObject) -> None:
    case = OPERATIONS[name](data.draw, True)
    note(case.note)
    _, push, grads = run_ours(case, data.draw(st.integers(0, 1000)))

    step = 1e-5
    for which, analytic in enumerate(grads):
        numeric = np.zeros_like(analytic)
        for at in np.ndindex(analytic.shape):
            ends = []
            for sign in (1, -1):
                moved = [a.copy() for a in case.arrays]
                moved[which][at] += sign * step
                ends.append((case.run(*map(tt.tensor, moved)).numpy() * push).sum())
            numeric[at] = (ends[0] - ends[1]) / (2 * step)
        scale = max(1.0, float(np.abs(numeric).max(initial=0)))
        error = float(np.abs(analytic - numeric).max(initial=0)) / scale
        note_error("finite differences", name, error)
        assert error < 1e-6
