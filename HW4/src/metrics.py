from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def w2_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Exact 2-Wasserstein distance between two equal-size empirical point clouds."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    cost = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    r, c = linear_sum_assignment(cost)
    return float(np.sqrt(cost[r, c].mean()))


@torch.no_grad()
def straightness(model, x0: torch.Tensor, n_steps: int = 100, batch: int = 1000) -> dict:
    """S = int_0^1 E||(x1 - x0) - u_theta(x_t, t)||^2 dt along the model's own (Euler) paths.

    S = 0 exactly when every sampled path is a straight line at constant speed.
    Reported per dimension and relative to E||x1 - x0||^2 (so it compares across datasets).
    """
    device = next(model.parameters()).device
    s_sum, disp_sum, n = 0.0, 0.0, 0
    for i in range(0, len(x0), batch):
        x = start = x0[i:i + batch].to(device)
        vs = []
        for k in range(n_steps):
            v = model(x, torch.full((len(x),), k / n_steps, device=device))
            vs.append(v)
            x = x + v / n_steps
        disp = (x - start).flatten(1)
        s_sum += sum(((disp - v.flatten(1)).pow(2).sum(1)) for v in vs).sum().item() / n_steps
        disp_sum += disp.pow(2).sum().item()
        n += len(x)
    dim = x0[0].numel()
    return {"per_dim": s_sum / n / dim, "relative": s_sum / disp_sum}


def ot_pairing_gain(sample_data, dim_shape, batch_sizes, n_rep: int = 20, seed: int = 0) -> dict:
    """Training-free diagnostic: mean ||x1 - x0||^2 under minibatch-OT pairing divided by the same
    quantity under independent pairing, for each batch size (lower = OT shortens paths more)."""
    g = torch.Generator().manual_seed(seed)
    out = {}
    for b in batch_sizes:
        ratios = []
        for _ in range(n_rep):
            x1 = sample_data(b, g).flatten(1)
            x0 = torch.randn(b, int(np.prod(dim_shape)), generator=g)
            cost = torch.cdist(x0, x1).pow(2).numpy()
            r, c = linear_sum_assignment(cost)
            ratios.append(cost[r, c].mean() / np.trace(cost) * b)
        out[int(b)] = float(np.mean(ratios))
    return out


def kid(feat_real: np.ndarray, feat_gen: np.ndarray, n_subsets: int = 50, subset_size: int = 1000, seed: int = 0):
    """Kernel Inception Distance (computed on our classifier's features): unbiased MMD^2 with the
    cubic polynomial kernel k(x, y) = (x.y / d + 1)^3, averaged over random subsets. Returns (mean, std).

    Both feature sets are divided by the RMS of the real features, so KID's scale does not depend
    on the classifier's arbitrary activation magnitude (the real set is fixed, so this is one constant).
    """
    rng = np.random.default_rng(seed)
    fr, fg = np.asarray(feat_real, np.float64), np.asarray(feat_gen, np.float64)
    scale = np.sqrt((fr ** 2).mean())
    fr, fg = fr / scale, fg / scale
    # Subsets of at most half of each set, so they differ between draws and the std is meaningful.
    d, m = fr.shape[1], min(subset_size, len(fr) // 2, len(fg) // 2)
    vals = []
    for _ in range(n_subsets):
        x = fg[rng.choice(len(fg), m, replace=False)]
        y = fr[rng.choice(len(fr), m, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        mmd = ((kxx.sum() - np.trace(kxx)) + (kyy.sum() - np.trace(kyy))) / (m * (m - 1)) - 2 * kxy.mean()
        vals.append(mmd)
    return float(np.mean(vals)), float(np.std(vals))


def class_histogram(logits: torch.Tensor) -> list[float]:
    """Fraction of samples the classifier assigns to each digit."""
    counts = torch.bincount(logits.argmax(1), minlength=10).float()
    return (counts / counts.sum()).tolist()


@torch.no_grad()
def nn_distances(query: torch.Tensor, ref: torch.Tensor, device="cpu", chunk: int = 500):
    """Euclidean distance from each query row to its nearest and second-nearest row of ref.

    Returns (d1, d1 / d2, index of the nearest ref row) as numpy arrays.
    d1 ~ 0 means the query is a copy of a ref point.
    """
    q, r = query.flatten(1).float(), ref.flatten(1).float().to(device)
    d1s, ratios, idx = [], [], []
    for i in range(0, len(q), chunk):
        d = torch.cdist(q[i:i + chunk].to(device), r)
        top = d.topk(2, dim=1, largest=False)
        vals = top.values.cpu()
        d1s.append(vals[:, 0])
        ratios.append(vals[:, 0] / vals[:, 1].clamp_min(1e-12))
        idx.append(top.indices[:, 0].cpu())
    return torch.cat(d1s).numpy(), torch.cat(ratios).numpy(), torch.cat(idx).numpy()
