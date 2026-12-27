"""The transformer example, on the short text sample in the repo."""

import sys
from pathlib import Path

import numpy as np
import tinytorch as tt
from tinytorch import optim

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "examples"))
from char_transformer import CharModel, bigram_loss, held_out, windows  # noqa: E402


def sample() -> tuple[np.ndarray, int]:
    text = (ROOT / "tests/fixtures/shakespeare_sample.txt").read_text()
    letters = sorted(set(text))
    return np.array([letters.index(c) for c in text]), len(letters)


def test_a_position_never_sees_the_future() -> None:
    tt.manual_seed(0)
    model = CharModel(10, context=8, width=16, heads=2, layers=2)
    ids = np.random.default_rng(0).integers(0, 10, (2, 8))
    changed = ids.copy()
    changed[:, 5:] = (changed[:, 5:] + 1) % 10
    before, after = model(ids).numpy(), model(changed).numpy()
    np.testing.assert_allclose(before[:, :5], after[:, :5], atol=1e-6)
    assert abs(before[:, 5:] - after[:, 5:]).max() > 1e-3


def test_it_learns() -> None:
    ids, vocabulary = sample()
    tt.manual_seed(0)
    rng = np.random.default_rng(0)
    model = CharModel(vocabulary, context=16, width=32, heads=2, layers=1)
    optimizer = optim.Adam(model.parameters(), 5e-3)
    losses = []
    for _ in range(150):
        optimizer.zero_grad()
        loss = model.loss(windows(ids, rng.integers(0, len(ids) - 17, 16), 17))
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert np.mean(losses[-10:]) < 0.75 * losses[0]


def test_bigram_baseline_on_a_known_text() -> None:
    # After 0 always comes 1, seen 50 times, plus one for each of the 2 letters: 51 / 52.
    ids = np.tile([0, 1], 50)
    expected = -(50 * np.log(51 / 52) + 49 * np.log(50 / 51)) / 99
    assert abs(bigram_loss(ids, ids, 2) - expected) < 1e-12


def test_held_out_windows_cover_every_target_once() -> None:
    rows = held_out(np.arange(100), 8)
    assert rows[:, 1:].ravel().tolist() == list(range(1, 1 + 8 * len(rows)))
