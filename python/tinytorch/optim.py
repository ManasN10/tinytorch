"""Optimizers. The update rules match PyTorch's step for step."""

import math
from collections.abc import Iterable

from ._core import Tensor, full, grad_enabled, set_grad_enabled


def _zeros_like(t: Tensor) -> Tensor:
    return full(t.shape, 0.0, t.dtype)


class Optimizer:
    def __init__(self, parameters: Iterable[Tensor]) -> None:
        self.parameters = list(parameters)

    def zero_grad(self) -> None:
        for p in self.parameters:
            p.grad = None

    def step(self) -> None:
        previous = grad_enabled()
        set_grad_enabled(False)
        try:
            self._update(
                [(i, p, p.grad) for i, p in enumerate(self.parameters) if p.grad is not None]
            )
        finally:
            set_grad_enabled(previous)

    def _update(self, ready: list[tuple[int, Tensor, Tensor]]) -> None:
        raise NotImplementedError


class SGD(Optimizer):
    def __init__(self, parameters: Iterable[Tensor], lr: float, momentum: float = 0.0) -> None:
        super().__init__(parameters)
        self.lr, self.momentum = lr, momentum
        self.velocity = [_zeros_like(p) for p in self.parameters] if momentum else []

    def _update(self, ready: list[tuple[int, Tensor, Tensor]]) -> None:
        for i, p, grad in ready:
            if self.momentum:
                v = self.velocity[i]
                v.mul_(self.momentum)
                v.add_(grad)
                grad = v
            p.add_(grad, -self.lr)


class Adam(Optimizer):
    def __init__(
        self,
        parameters: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        super().__init__(parameters)
        self.lr, self.betas, self.eps = lr, betas, eps
        self.steps = [0] * len(self.parameters)
        self.mean = [_zeros_like(p) for p in self.parameters]
        self.square = [_zeros_like(p) for p in self.parameters]

    def _update(self, ready: list[tuple[int, Tensor, Tensor]]) -> None:
        b1, b2 = self.betas
        for i, p, grad in ready:
            self.steps[i] += 1
            mean, square = self.mean[i], self.square[i]
            mean.mul_(b1)
            mean.add_(grad, 1 - b1)
            square.mul_(b2)
            square.add_(grad * grad, 1 - b2)
            # Both averages start at 0, so early values are too small; this corrects them.
            size = self.lr / (1 - b1 ** self.steps[i])
            spread = square.sqrt() * (1 / math.sqrt(1 - b2 ** self.steps[i])) + self.eps
            p.add_(mean / spread, -size)
