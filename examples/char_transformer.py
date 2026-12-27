"""Train a small transformer to predict the next character of Shakespeare.

It is built only from Tiny Torch's own operations, and has to beat a bigram table, which
predicts each character from the one before it.
"""

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import tinytorch as tt
from tinytorch import data, nn, optim

ROOT = Path(__file__).parents[1]


class Attention(nn.Module):
    """Lets each position gather information from itself and the positions before it."""

    def __init__(self, width: int, heads: int, context: int) -> None:
        self.heads = heads
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width)
        # Minus infinity above the diagonal: after softmax, the future has weight 0.
        self.mask = tt.tensor(np.triu(np.full((context, context), -np.inf, np.float32), 1))

    def forward(self, x: tt.Tensor) -> tt.Tensor:
        batch, length, width = x.shape

        def split(t: tt.Tensor) -> tt.Tensor:  # to (batch, heads, length, width of one head)
            return t.reshape(batch, length, self.heads, -1).transpose(1, 2)

        q, k, v = split(self.query(x)), split(self.key(x)), split(self.value(x))
        scores = q @ k.transpose(-1, -2) * (1 / math.sqrt(width // self.heads))
        weights = (scores + self.mask[:length, :length]).softmax(-1)
        return self.out((weights @ v).transpose(1, 2).reshape(batch, length, width))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, context: int) -> None:
        self.norm1 = nn.LayerNorm(width)
        self.attention = Attention(width, heads, context)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.ReLU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: tt.Tensor) -> tt.Tensor:
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class CharModel(nn.Module):
    def __init__(
        self, vocabulary: int, context: int = 64, width: int = 96, heads: int = 4, layers: int = 2
    ) -> None:
        self.context = context
        self.characters = nn.Embedding(vocabulary, width)
        self.positions = nn.Embedding(context, width)
        self.blocks = [Block(width, heads, context) for _ in range(layers)]
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocabulary)

    def forward(self, ids: np.ndarray) -> tt.Tensor:
        """(batch, length) character numbers to (batch, length, vocabulary) scores."""
        x = self.characters(ids) + self.positions(np.arange(ids.shape[1]))
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

    def loss(self, ids: np.ndarray) -> tt.Tensor:
        """`ids` holds one character more than the model reads: the last target."""
        scores = self(ids[:, :-1])
        return nn.cross_entropy(scores.reshape(-1, scores.shape[-1]), ids[:, 1:].reshape(-1))


def windows(ids: np.ndarray, starts: np.ndarray, length: int) -> np.ndarray:
    return ids[starts[:, None] + np.arange(length)]


def bigram_loss(train: np.ndarray, test: np.ndarray, vocabulary: int) -> float:
    """Counts which character follows which, plus one so that nothing is impossible."""
    counts = np.ones((vocabulary, vocabulary))
    np.add.at(counts, (train[:-1], train[1:]), 1)
    chances = counts / counts.sum(1, keepdims=True)
    return float(-np.log(chances[test[:-1], test[1:]]).mean())


def held_out(ids: np.ndarray, context: int) -> np.ndarray:
    """All of the held-out text, cut into windows that share only their end characters."""
    return windows(ids, np.arange(0, len(ids) - context - 1, context), context + 1)


def evaluate(model: CharModel, rows: np.ndarray) -> float:
    with tt.no_grad():
        parts = [
            (model.loss(rows[i : i + 64]).item(), len(rows[i : i + 64]))
            for i in range(0, len(rows), 64)
        ]
    return sum(loss * n for loss, n in parts) / len(rows)


def generate(model: CharModel, start: np.ndarray, count: int, rng: np.random.Generator) -> Any:
    ids = list(start)
    with tt.no_grad():
        for _ in range(count):
            scores = model(np.array([ids[-model.context :]]))[0, -1].numpy().astype(np.float64)
            chances = np.exp(scores - scores.max())
            ids.append(int(rng.choice(len(chances), p=chances / chances.sum())))
    return ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    text = data.shakespeare()
    letters = sorted(set(text))
    number = {letter: i for i, letter in enumerate(letters)}
    ids = np.array([number[c] for c in text])
    cut = int(0.9 * len(ids))
    train, test = ids[:cut], ids[cut:]
    baseline = bigram_loss(train, test, len(letters))

    tt.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = CharModel(len(letters))
    size = sum(math.prod(p.shape) for p in model.parameters())
    print(f"{size:,} parameters. Bigram baseline: {baseline:.3f} nats per character")
    optimizer = optim.Adam(model.parameters(), args.lr)
    rows = held_out(test, model.context)
    history = []
    started = time.perf_counter()
    for step in range(1, args.steps + 1):
        starts = rng.integers(0, len(train) - model.context - 1, args.batch)
        optimizer.lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        optimizer.zero_grad()
        loss = model.loss(windows(train, starts, model.context + 1))
        loss.backward()
        optimizer.step()
        if step % 500 == 0 or step == args.steps:
            history.append({"step": step, "held_out_loss": evaluate(model, rows)})
            print(f"step {step}: held-out loss {history[-1]['held_out_loss']:.3f}", flush=True)
    seconds = time.perf_counter() - started
    newline = np.array([number["\n"]])
    sample = "".join(letters[i] for i in generate(model, newline, 300, rng)).strip()
    print(f"\n{sample}")
    report = {
        "parameters": size,
        "bigram_loss": baseline,
        "history": history,
        "train_seconds": round(seconds, 1),
        "threads": tt.get_num_threads(),
        "sample": sample,
    }
    (ROOT / "results/char_model.json").write_text(json.dumps(report, indent=2) + "\n")
    if history[-1]["held_out_loss"] >= baseline:
        raise SystemExit("the transformer did not beat the bigram baseline")


if __name__ == "__main__":
    main()
