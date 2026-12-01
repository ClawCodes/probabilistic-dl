from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


# --------------------------------------------------------------------------- toy
def two_moons(n: int, noise: float = 0.05, seed: int = 0, return_labels: bool = False):
    """Two interleaved half-circles, centered and scaled to roughly match N(0, I).

    With return_labels, also returns which moon (0 = upper, 1 = lower) each point is on.
    """
    rng = np.random.default_rng(seed)
    n_upper = n // 2
    a = rng.uniform(0, np.pi, n_upper)
    b = rng.uniform(0, np.pi, n - n_upper)
    upper = np.stack([np.cos(a), np.sin(a)], 1)
    lower = np.stack([1 - np.cos(b), 0.5 - np.sin(b)], 1)
    x = np.concatenate([upper, lower]) + noise * rng.standard_normal((n, 2))
    x = (x - np.array([0.5, 0.25])) * 2.0
    labels = np.r_[np.zeros(n_upper, int), np.ones(n - n_upper, int)]
    order = rng.permutation(n)
    x = x[order].astype(np.float32)
    return (x, labels[order]) if return_labels else x


def toy_splits(n_train: int = 1000, n_test: int = 1000, n_eval: int = 2000):
    """Fixed train/test sets (for the loss curves) and two fresh reference sets.

    `eval_a` is the target for W2; W2(eval_a, eval_b) is the metric's noise floor,
    i.e. the W2 a perfect model would get with this many samples.
    """
    return {
        "train": two_moons(n_train, seed=0),
        "test": two_moons(n_test, seed=1),
        "eval_a": two_moons(n_eval, seed=2),
        "eval_b": two_moons(n_eval, seed=3),
    }


# ------------------------------------------------------------------------- MNIST
def load_mnist(train: bool = True):
    """MNIST as float tensors in [-1, 1], shape (N, 1, 28, 28), plus integer labels."""
    import torchvision

    ds = torchvision.datasets.MNIST(DATA, train=train, download=True)
    x = ds.data.float().div(255).mul(2).sub(1).unsqueeze(1)
    return x, ds.targets.clone()


def subset(x: torch.Tensor, y: torch.Tensor, n: int, seed: int = 0):
    """Class-balanced random subset of size n (n // 10 per digit); n >= len(x) returns everything."""
    if n >= len(x):
        return x, y
    g = torch.Generator().manual_seed(seed)
    idx = []
    for c in range(10):
        pool = torch.nonzero(y == c).flatten()
        idx.append(pool[torch.randperm(len(pool), generator=g)[: n // 10]])
    idx = torch.cat(idx)
    return x[idx], y[idx]
