"""Train a small classifier on MNIST: 784 pixels, 128 hidden units, 10 digits."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import tinytorch as tt
from tinytorch import data, nn, optim

ROOT = Path(__file__).parents[1]


def prepare(images: np.ndarray) -> np.ndarray:
    return ((images.reshape(-1, 784) / 255.0 - 0.1307) / 0.3081).astype(np.float32)


def accuracy(model: nn.Module, x: np.ndarray, y: np.ndarray) -> float:
    with tt.no_grad():
        return float((model(tt.tensor(x)).numpy().argmax(1) == y).mean())


def train(
    seed: int, x: np.ndarray, y: np.ndarray, epochs: int, batch: int, lr: float
) -> tuple[nn.Module, list[float]]:
    tt.manual_seed(seed)
    shuffle = np.random.default_rng(seed)
    model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    optimizer = optim.Adam(model.parameters(), lr)
    losses = []
    for _ in range(epochs):
        order = shuffle.permutation(len(x))
        for start in range(0, len(x), batch):
            pick = order[start : start + batch]
            optimizer.zero_grad()
            loss = nn.cross_entropy(model(tt.tensor(x[pick])), y[pick])
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return model, losses


def plot(losses: list[float], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(losses, color="#2a78d6", linewidth=2)
    ax.set(xlabel="Training step", ylabel="Cross-entropy loss", ylim=(0, None))
    ax.set_title("Training loss on the 500-image fixture", loc="left")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--fixture", action="store_true", help="use the 500 images in the repo")
    args = parser.parse_args()

    if args.fixture:
        with np.load(ROOT / "tests/fixtures/mnist_500.npz") as f:
            x, y = prepare(f["images"]), f["labels"].astype(np.int64)
        started = time.perf_counter()
        model, losses = train(0, x[:400], y[:400], epochs=30, batch=50, lr=1e-3)
        seconds = time.perf_counter() - started
        plot(losses, Path("demo_loss.png"))
        print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f} in {len(losses)} steps, {seconds:.1f} s")
        print(f"accuracy on 100 images it never saw: {accuracy(model, x[400:], y[400:]):.0%}")
        print("wrote demo_loss.png")
        return

    train_images, train_labels, test_images, test_labels = data.mnist()
    x, y = prepare(train_images), train_labels.astype(np.int64)
    test_x, test_y = prepare(test_images), test_labels.astype(np.int64)
    runs = []
    for seed in args.seeds:
        started = time.perf_counter()
        model, losses = train(seed, x, y, args.epochs, batch=100, lr=1e-3)
        seconds = time.perf_counter() - started
        score = accuracy(model, test_x, test_y)
        runs.append({"seed": seed, "test_accuracy": score, "train_seconds": round(seconds, 2)})
        print(f"seed {seed}: test accuracy {score:.2%} after {args.epochs} epochs, {seconds:.1f} s")
    report = {
        "epochs": args.epochs,
        "threads": tt.get_num_threads(),
        "machine": platform.machine(),
        "runs": runs,
    }
    (ROOT / "results/mnist.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
