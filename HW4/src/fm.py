"""Conditional flow matching (Day 21). Convention: t=0 is noise x0 ~ N(0, I), t=1 is data x1."""
from __future__ import annotations

import torch
from scipy.optimize import linear_sum_assignment

SOLVER_NFE = {"euler": 1, "midpoint": 2, "rk4": 4}  # network evaluations per step


def pair(x0: torch.Tensor, x1: torch.Tensor, coupling: str):
    """Pair noise with data. "independent": as drawn. "ot": the minibatch permutation of x1
    minimizing sum_i ||x0_i - x1_pi(i)||^2 (Hungarian algorithm)."""
    if coupling == "independent":
        return x0, x1
    if coupling != "ot":
        raise ValueError(coupling)
    cost = torch.cdist(x0.flatten(1), x1.flatten(1)).pow(2)
    _, cols = linear_sum_assignment(cost.detach().cpu().numpy())
    return x0, x1[torch.as_tensor(cols, device=x1.device)]


def sample_t(n: int, scheme: str, device, generator=None) -> torch.Tensor:
    """"uniform": t ~ U[0, 1]. "logit_normal": t = sigmoid(z), z ~ N(0, 1), concentrating mass mid-path."""
    if scheme == "uniform":
        return torch.rand(n, generator=generator).to(device)
    if scheme == "logit_normal":
        return torch.sigmoid(torch.randn(n, generator=generator)).to(device)
    raise ValueError(scheme)


def cfm_loss(model, x1, coupling="independent", t_scheme="uniform", t=None, generator=None):
    """Per-sample CFM loss ||u_theta(x_t, t) - (x1 - x0)||^2 (mean over dimensions), and the t used.

    x_t = t x1 + (1 - t) x0 is the linear ("conditional OT") path; its velocity is x1 - x0.
    Pass `t` to evaluate at fixed times; pass `generator` for reproducible evaluation noise.
    """
    x0 = torch.randn(x1.shape, generator=generator).to(x1.device)
    x0, x1 = pair(x0, x1, coupling)
    if t is None:
        t = sample_t(len(x1), t_scheme, x1.device, generator)
    tb = t.view(-1, *[1] * (x1.dim() - 1))
    xt = tb * x1 + (1 - tb) * x0
    per_sample = (model(xt, t) - (x1 - x0)).pow(2).flatten(1).mean(1)
    return per_sample, t


@torch.no_grad()
def integrate(model, x0, n_steps: int, solver: str = "euler", return_traj: bool = False):
    """Solve dx/dt = u_theta(x, t) from t=0 to t=1 with fixed steps.

    Returns x1, or (x1, traj) with traj of shape (n_steps + 1, *x0.shape) on the CPU.
    """
    def f(x, t):
        return model(x, torch.full((len(x),), t, device=x.device))

    dt, x = 1.0 / n_steps, x0
    traj = [x0.cpu()] if return_traj else None
    for i in range(n_steps):
        t = i * dt
        if solver == "euler":
            x = x + dt * f(x, t)
        elif solver == "midpoint":
            x = x + dt * f(x + 0.5 * dt * f(x, t), t + 0.5 * dt)
        elif solver == "rk4":
            k1 = f(x, t)
            k2 = f(x + 0.5 * dt * k1, t + 0.5 * dt)
            k3 = f(x + 0.5 * dt * k2, t + 0.5 * dt)
            k4 = f(x + dt * k3, t + dt)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            raise ValueError(solver)
        if return_traj:
            traj.append(x.cpu())
    return (x, torch.stack(traj)) if return_traj else x


@torch.no_grad()
def sample(model, x0, nfe: int, solver: str = "euler", batch: int = 1000):
    """Generate from noise x0 with a budget of `nfe` network evaluations, in batches."""
    n_steps = max(1, nfe // SOLVER_NFE[solver])
    device = next(model.parameters()).device
    return torch.cat([integrate(model, x0[i:i + batch].to(device), n_steps, solver).cpu()
                      for i in range(0, len(x0), batch)])
