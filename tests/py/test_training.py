"""Layers and optimizers against PyTorch, starting from the same weights."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import tinytorch as tt
import torch
from conftest import merge_into_report
from tinytorch import nn, optim
from torch import nn as torch_nn

OPTIMIZERS: dict[str, tuple[Callable[..., Any], Callable[..., Any]]] = {
    "SGD": (lambda p: optim.SGD(p, 0.1), lambda p: torch.optim.SGD(p, 0.1)),
    "SGD with momentum": (
        lambda p: optim.SGD(p, 0.05, momentum=0.9),
        lambda p: torch.optim.SGD(p, 0.05, momentum=0.9),
    ),
    "Adam": (lambda p: optim.Adam(p, 0.003), lambda p: torch.optim.Adam(p, 0.003)),
}


def same_weights(ours: nn.Module, theirs: torch_nn.Module) -> None:
    pairs = list(zip(ours.parameters(), theirs.parameters(), strict=True))
    with tt.no_grad():
        for p, q in pairs:
            assert p.shape == tuple(q.shape)
            p.copy_(tt.tensor(q.detach().numpy()))


@pytest.mark.parametrize("name", OPTIMIZERS)
def test_loss_curve_tracks_pytorch(name: str) -> None:
    """AC5: the largest gap in the first 100 steps, in float64, on the MNIST fixture."""
    with np.load(Path(__file__).parents[1] / "fixtures" / "mnist_500.npz") as data:
        images = data["images"].reshape(-1, 784) / 255.0
        labels = data["labels"].astype(np.int64)
    torch.manual_seed(0)
    f64 = {"dtype": torch.float64}
    theirs = torch_nn.Sequential(
        torch_nn.Linear(784, 64, **f64),
        torch_nn.ReLU(),
        torch_nn.LayerNorm(64, **f64),
        torch_nn.Linear(64, 10, **f64),
    )
    ours = nn.Sequential(
        nn.Linear(784, 64, dtype=tt.float64),
        nn.ReLU(),
        nn.LayerNorm(64, dtype=tt.float64),
        nn.Linear(64, 10, dtype=tt.float64),
    )
    same_weights(ours, theirs)
    make_ours, make_theirs = OPTIMIZERS[name]
    opt, torch_opt = make_ours(ours.parameters()), make_theirs(theirs.parameters())

    curves = []
    for step in range(100):
        at = slice(step * 50 % 500, step * 50 % 500 + 50)
        opt.zero_grad()
        loss = nn.cross_entropy(ours(tt.tensor(images[at])), labels[at])
        loss.backward()
        opt.step()
        torch_opt.zero_grad()
        torch_loss = torch.nn.functional.cross_entropy(
            theirs(torch.tensor(images[at])), torch.tensor(labels[at])
        )
        torch_loss.backward()
        torch_opt.step()
        curves.append((loss.item(), torch_loss.item()))

    gap = max(abs(a - b) for a, b in curves)
    assert curves[-1][0] < curves[0][0] / 2  # it did learn
    first, last = curves[0][0], curves[-1][0]
    merge_into_report(
        "loss_curve.json", {name: {"largest_gap": gap, "first_loss": first, "last_loss": last}}
    )
    assert gap < 1e-4


def test_embedding_layer_and_parameter_names() -> None:
    class Model(nn.Module):
        def __init__(self) -> None:
            self.table = nn.Embedding(5, 3)
            self.blocks = [nn.Linear(3, 3, bias=False), nn.LayerNorm(3)]
            self.constant = tt.tensor([1.0])

        def forward(self, x: Any) -> tt.Tensor:
            return self.blocks[1](self.blocks[0](self.table(x)))

    model = Model()
    names = [name for name, _ in model.named_parameters()]
    assert names == ["table.weight", "blocks.0.weight", "blocks.1.weight", "blocks.1.bias"]
    model([[1, 1], [4, 0]]).sum().backward()
    grad = model.table.weight.grad.numpy()
    assert grad.shape == (5, 3)
    assert (grad[2:4] == 0).all()  # rows that were never picked


def test_initial_weights_have_pytorchs_range() -> None:
    tt.manual_seed(0)
    weight = nn.Linear(400, 300).weight.numpy()
    assert abs(weight).max() <= 1 / 20
    assert abs(weight.std() - (1 / 20) / np.sqrt(3)) < 1e-3


def test_optimizer_skips_unused_parameters() -> None:
    a, b = tt.tensor([1.0], requires_grad=True), tt.tensor([1.0], requires_grad=True)
    opt = optim.Adam([a, b])
    (a * 2.0).backward()
    opt.step()
    assert a.item() < 1
    assert b.item() == 1
