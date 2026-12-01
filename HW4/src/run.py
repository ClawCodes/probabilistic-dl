"""HW4: conditional flow matching on two moons (toy) and MNIST.

    uv run python -m src.run --experiment toy|mnist|all [--quick] [--retrain] [--main-arch unet|mlp]

Trained weights are cached in outputs/weights/ and evaluations in outputs/evals/, so rerunning
only redoes what is missing (use --retrain to force). --quick writes to outputs_quick/ instead.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .classifier import embed, get_classifier
from .data import ROOT, load_mnist, subset, toy_splits, two_moons
from .fm import SOLVER_NFE, cfm_loss, integrate, pair, sample
from .metrics import class_histogram, kid, nn_distances, ot_pairing_gain, straightness, w2_exact
from .model import MLPVelocity, SmallUNet, n_params

# --------------------------------------------------------------------- configuration
TOY = dict(hidden=64, depth=3, temb=32, steps=10_000, batch=256, lr=1e-3, eval_every=250,
           nfe_grid=[1, 2, 4, 8, 16, 32, 64, 128])
# Every MNIST network shares the same optimizer, lr, schedule, batch, steps, grad clipping and data,
# so the architecture comparison changes only the network.
MNIST = dict(unet_c=32, mlp_hidden=272, mlp_wide_hidden=1024, mlp_depth=3, mlp_temb=128, steps=10_000, batch=128, lr=1e-3,
             eval_every=500, n_gen=2000, nfe_list=[1, 2, 4, 8, 16, 32, 100], grid_nfe=[1, 2, 4, 16, 100],
             memo_sizes=[100, 1000, 10_000, 60_000], arch_memo_size=1000, ot_batch_sizes=[32, 128, 512, 2048])
# Smoke test: same experiments and figures, on smaller datasets with shorter training (~15 min total).
QUICK = dict(toy=dict(steps=2000, eval_every=100),
             mnist=dict(steps=1500, eval_every=100, n_gen=500, memo_sizes=[100, 1000, 5000],
                        ot_batch_sizes=[32, 128, 512]))

# Fixed entity -> color (categorical palette slots in fixed order; never reassigned by rank).
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
ARCHS = ("unet", "mlp", "mlp_wide")
ARCH_STYLE = {"unet": (BLUE, "U-Net"), "mlp": (MAGENTA, "MLP"), "mlp_wide": (YELLOW, "wide MLP")}
INK, INK2 = "#1f1f1f", "#6b6b6b"
SOLVER_STYLE = {"euler": "-", "midpoint": "--", "rk4": ":"}

plt.rcParams.update({
    "figure.constrained_layout.use": True, "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.8,
    "lines.markersize": 4, "legend.frameon": False, "legend.fontsize": 8,
})


def seed_everything(seed: int = 0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def mnist_device():
    return "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


# -------------------------------------------------------------------------- training
@torch.no_grad()
def eval_loss(model, x, coupling, t_scheme, batch, n_rep=1, seed=123):
    """Mean CFM loss over x with fixed evaluation noise, using the model's own coupling and t scheme."""
    g = torch.Generator().manual_seed(seed)
    model.eval()
    total, count = 0.0, 0
    for _ in range(n_rep):
        for i in range(0, len(x), batch):
            per, _ = cfm_loss(model, x[i:i + batch], coupling, t_scheme, generator=g)
            total += per.sum().item(); count += len(per)
    model.train()
    return total / count


def train_model(model, x_train, x_test, *, coupling, t_scheme, steps, batch, lr, eval_every,
                n_eval=2000, n_rep=1, seed=0):
    """AdamW + cosine decay on the CFM loss. Returns history of train/test loss on fixed subsets."""
    seed_everything(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    n, b = len(x_train), min(batch, len(x_train))
    ev_train = x_train[torch.randperm(n)[:n_eval].to(x_train.device)]
    ev_test = x_test[:n_eval]
    history = {"step": [], "train": [], "test": []}
    perm, pos = torch.randperm(n), 0
    model.train()
    for step in range(1, steps + 1):
        if pos + b > n:
            perm, pos = torch.randperm(n), 0
        x1 = x_train[perm[pos:pos + b].to(x_train.device)]
        pos += b
        loss = cfm_loss(model, x1, coupling, t_scheme)[0].mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % eval_every == 0 or step == steps:
            history["step"].append(step)
            history["train"].append(eval_loss(model, ev_train, coupling, t_scheme, b, n_rep))
            history["test"].append(eval_loss(model, ev_test, coupling, t_scheme, b, n_rep))
    model.eval()
    return history


def get_run(name, build, x_train, x_test, out, retrain, **train_kw):
    """Load a cached model+history from out/weights/<name>.pt, or train and save it."""
    path = out / "weights" / f"{name}.pt"
    model = build()
    if path.exists() and not retrain:
        ckpt = torch.load(path, map_location=next(model.parameters()).device)
        if ckpt["spec"] == train_kw:  # retrain if the cached run used different settings
            model.load_state_dict(ckpt["state"])
            model.eval()
            return model, ckpt["history"]
    t0 = time.time()
    history = train_model(model, x_train, x_test, **train_kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "history": history, "spec": dict(train_kw)}, path)
    (out / "evals" / f"{name}.pt").unlink(missing_ok=True)  # stale evaluation
    print(f"  trained {name} ({n_params(model):,} params) in {time.time() - t0:.0f}s; "
          f"final train/test loss {history['train'][-1]:.4f}/{history['test'][-1]:.4f}")
    return model, history


def save_fig(fig, figs: Path, name: str):
    figs.mkdir(parents=True, exist_ok=True)
    fig.savefig(figs / f"{name}.png")
    plt.close(fig)


def label_end(ax, x, y, text, color=INK):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=color)


# =============================================================================== TOY
# The baseline appears in every comparison under one name; other models name only what they change.
BASELINE_LABEL = "baseline (independent, uniform t)"
TOY_RUNS = {  # name -> (coupling, t_scheme, color, label)
    "independent": ("independent", "uniform", BLUE, BASELINE_LABEL),
    "ot": ("ot", "uniform", ORANGE, "OT"),
    "logit_normal": ("independent", "logit_normal", AQUA, "logit-normal t"),
}
PAIRING_LABEL = {"independent": "independent", "ot": "OT"}  # short names for per-panel titles


def run_toy(cfg, out, figs, retrain):
    print("== toy: N(0, I) -> two moons")
    data = toy_splits()
    x_train, x_test = torch.from_numpy(data["train"]), torch.from_numpy(data["test"])
    eval_a, eval_labels = two_moons(2000, seed=2, return_labels=True)

    models, hist = {}, {}
    for name, (coupling, t_scheme, *_) in TOY_RUNS.items():
        models[name], hist[name] = get_run(
            f"toy_{name}", lambda: MLPVelocity(2, cfg["hidden"], cfg["depth"], cfg["temb"]),
            x_train, x_test, out, retrain, coupling=coupling, t_scheme=t_scheme, steps=cfg["steps"],
            batch=cfg["batch"], lr=cfg["lr"], eval_every=cfg["eval_every"], n_eval=1000, n_rep=5)

    g = torch.Generator().manual_seed(10)
    x0 = torch.randn(2000, 2, generator=g)
    m = {"n_params": n_params(models["independent"]),
         "w2_noise_floor": w2_exact(eval_a, data["eval_b"]), "w2": {}, "straightness": {}, "final_loss": {}}

    # Sanity check: OT pairing shortens the mean squared pair distance.
    x1b = x_train[:cfg["batch"]]; x0b = torch.randn(cfg["batch"], 2, generator=g)
    m["mean_pair_sqdist"] = {c: (lambda a, b: (b - a).pow(2).sum(1).mean().item())(*pair(x0b, x1b, c))
                             for c in ("independent", "ot")}

    for name, model in models.items():
        m["final_loss"][name] = {"train": hist[name]["train"][-1], "test": hist[name]["test"][-1]}
        m["straightness"][name] = straightness(model, x0)
        m["w2"][name] = {s: {nfe: w2_exact(sample(model, x0, nfe, s).numpy(), eval_a)
                             for nfe in cfg["nfe_grid"] if nfe >= k}
                         for s, k in SOLVER_NFE.items()}

    # Loss as a function of t (test set, fixed t, fixed noise), for the time-sampling comparison.
    t_grid = np.linspace(0.02, 0.98, 25)
    m["loss_vs_t"] = {"t": t_grid.tolist()}
    for name in ("independent", "logit_normal"):
        g_t = torch.Generator().manual_seed(7)
        with torch.no_grad():
            m["loss_vs_t"][name] = [np.mean([cfm_loss(models[name], x_test, t=torch.full((len(x_test),), float(t)),
                                                      generator=g_t)[0].mean().item() for _ in range(5)])
                                    for t in t_grid]

    toy_figures(cfg, data, models, hist, m, x0, eval_labels, eval_a, figs)
    return m


def moon_of(points, ref, ref_labels):
    """Which moon each point landed on (label of its nearest reference point)."""
    d = torch.cdist(torch.as_tensor(points), torch.as_tensor(ref))
    return ref_labels[d.argmin(1).numpy()]


def toy_figures(cfg, data, models, hist, m, x0, eval_labels, eval_a, figs):
    lim = (-3.5, 3.5)

    # Loss curves: train (solid) vs test (dashed) for every toy model.
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for name, (*_, color, label) in TOY_RUNS.items():
        ax.plot(hist[name]["step"], hist[name]["train"], color=color, label=f"{label} (train)")
        ax.plot(hist[name]["step"], hist[name]["test"], color=color, ls="--", label=f"{label} (test)")
    ax.set(xlabel="optimizer step", ylabel="CFM loss (MSE per dim)", title="Two moons: train vs. test CFM loss")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    save_fig(fig, figs, "toy_loss_curves")

    # Training pairs (top) and learned sampling paths (bottom): independent vs OT.
    g = torch.Generator().manual_seed(3)
    x1b = torch.from_numpy(data["train"][:cfg["batch"]]); x0b = torch.randn(cfg["batch"], 2, generator=g)
    fig, axes = plt.subplots(2, 2, figsize=(7, 7), sharex=True, sharey=True)
    for j, name in enumerate(("independent", "ot")):
        color, label = TOY_RUNS[name][2], PAIRING_LABEL[name]
        a, b = pair(x0b, x1b, TOY_RUNS[name][0])
        ax = axes[0, j]
        for p, q in zip(a[:96], b[:96]):
            ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=0.6, alpha=0.6)
        ax.scatter(a[:96, 0], a[:96, 1], s=6, color=INK2, zorder=3, label="noise $x_0$")
        ax.scatter(b[:96, 0], b[:96, 1], s=6, color=INK, marker="x", zorder=3, label="data $x_1$")
        ax.set_title(f"{label} pairing: training lines $x_0 \\to x_1$")
        _, traj = integrate(models[name], x0[:300], 100, "euler", return_traj=True)
        moon = moon_of(traj[-1], eval_a, eval_labels)
        ax = axes[1, j]
        for k in range(300):
            ax.plot(traj[:, k, 0], traj[:, k, 1], color=BLUE if moon[k] == 0 else ORANGE, lw=0.5, alpha=0.5)
        ax.scatter(traj[0, :, 0], traj[0, :, 1], s=4, color=INK2, zorder=3)
        ax.set_title(f"{label}: learned paths (S = {m['straightness'][name]['relative']:.3f})")
        ax.text(0.02, 0.02, "color = moon the path ends on", transform=ax.transAxes, fontsize=7, color=INK2)
    axes[0, 0].legend(loc="upper left")
    for ax in axes.flat:
        ax.set(xlim=lim, ylim=lim, aspect="equal")
    save_fig(fig, figs, "toy_trajectories")

    # Learned velocity field + pushed samples at five times.
    ts = [0.0, 0.25, 0.5, 0.75, 1.0]
    gx, gy = np.meshgrid(np.linspace(*lim, 17), np.linspace(*lim, 17))
    grid = torch.tensor(np.stack([gx.ravel(), gy.ravel()], 1), dtype=torch.float32)
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), sharex=True, sharey=True)
    for i, name in enumerate(("independent", "ot")):
        _, traj = integrate(models[name], x0[:1000], 100, "euler", return_traj=True)
        for j, t in enumerate(ts):
            ax = axes[i, j]
            with torch.no_grad():
                v = models[name](grid, torch.full((len(grid),), t)).numpy()
            ax.quiver(gx, gy, v[:, 0], v[:, 1], color=INK2, angles="xy", width=0.004, alpha=0.7)
            pts = traj[int(round(t * 100))]
            ax.scatter(pts[:, 0], pts[:, 1], s=2, color=TOY_RUNS[name][2], alpha=0.6)
            ax.set(xlim=lim, ylim=lim, aspect="equal", title=f"t = {t}")
        axes[i, 0].set_ylabel(PAIRING_LABEL[name] + " coupling")
    fig.suptitle("Learned velocity field $\\hat u_\\theta(x, t)$ (arrows) and samples $x_t$ (dots)", fontweight="bold")
    save_fig(fig, figs, "toy_vector_field")

    # W2 vs NFE: coupling x solver.
    def w2_panel(ax, names):
        from matplotlib.lines import Line2D
        for name in names:
            for s, ls in SOLVER_STYLE.items():
                w = m["w2"][name][s]
                ax.plot(list(w), list(w.values()), ls=ls, marker="o", color=TOY_RUNS[name][2])
        ax.axhline(m["w2_noise_floor"], color=INK2, lw=1, ls="-.")
        ax.text(1, m["w2_noise_floor"], " sampling noise floor", va="bottom", fontsize=7, color=INK2)
        ax.set(xscale="log", yscale="log", xlabel="network evaluations (NFE)", ylabel="$W_2$ to true two moons")
        # One legend (outside the axes, so constrained layout reserves room for it): models, then solvers.
        blank = Line2D([], [], ls="none")
        handles = ([Line2D([], [], color=TOY_RUNS[n][2], marker="o") for n in names] + [blank, blank]
                   + [Line2D([], [], color=INK2, ls=ls) for ls in SOLVER_STYLE.values()])
        labels = [TOY_RUNS[n][3] for n in names] + ["", "solver:"] + list(SOLVER_STYLE)
        ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1), title="model:",
                  alignment="left", fontsize=7)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    w2_panel(ax, ("independent", "ot"))
    ax.set_title("$W_2$ vs. NFE by coupling and solver")
    save_fig(fig, figs, "toy_w2_vs_nfe")

    # Time sampling: loss vs t, the two t densities (separate panel, no dual axis), W2 vs NFE.
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.4))
    t = np.array(m["loss_vs_t"]["t"])
    for name in ("independent", "logit_normal"):
        axes[0].plot(t, m["loss_vs_t"][name], marker="o", color=TOY_RUNS[name][2], label=TOY_RUNS[name][3])
    axes[0].set(xlabel="t", ylabel="test CFM loss at fixed t", title="Test CFM loss vs. t")
    axes[0].legend()
    tt = np.linspace(1e-3, 1 - 1e-3, 400)
    axes[1].plot(tt, np.ones_like(tt), color=BLUE, label="uniform")
    axes[1].plot(tt, np.exp(-np.log(tt / (1 - tt)) ** 2 / 2) / np.sqrt(2 * np.pi) / (tt * (1 - tt)),
                 color=AQUA, label="logit-normal")
    axes[1].set(xlabel="t", ylabel="density", title="Training distribution of t")
    axes[1].legend()
    w2_panel(axes[2], ("independent", "logit_normal"))
    axes[2].set_title("$W_2$ vs. NFE by t distribution and solver")
    save_fig(fig, figs, "toy_time_sampling")


# ============================================================================= MNIST
def run_mnist(cfg, out, figs, retrain, main_arch):
    print("== MNIST")
    device = mnist_device()
    xtr, ytr = load_mnist(True)
    xte, yte = load_mnist(False)
    clf, acc = get_classifier(out / "weights" / "classifier.pt", xtr, ytr, xte, yte, device)
    print(f"  classifier test accuracy {acc:.4f}")

    g = torch.Generator().manual_seed(0)
    n_gen = cfg["n_gen"]
    x_ref = xte[torch.randperm(len(xte), generator=g)[:n_gen]]          # real test images for KID / d_test
    x_test_loss = xte[torch.randperm(len(xte), generator=g)[:2000]].to(device)
    feat_ref, _ = embed(clf, x_ref, device)
    x0 = torch.randn(n_gen, 1, 28, 28, generator=torch.Generator().manual_seed(10))  # shared sampling noise
    kid_sub = min(1000, n_gen)

    feat_train_rand, _ = embed(clf, xtr[torch.randperm(len(xtr), generator=g)[:n_gen]], device)
    d_self, _, _ = nn_distances(xtr[:100], xtr, device)
    m = {"classifier_test_acc": acc,
         "kid_train_vs_test_baseline": kid(feat_ref.numpy(), feat_train_rand.numpy(), subset_size=kid_sub),
         "sanity_nn_train_to_itself_max": float(d_self.max()),
         "runs": {}}

    builders = {"unet": lambda: SmallUNet(cfg["unet_c"]).to(device),
                "mlp": lambda: MLPVelocity(784, cfg["mlp_hidden"], cfg["mlp_depth"], cfg["mlp_temb"]).to(device),
                "mlp_wide": lambda: MLPVelocity(784, cfg["mlp_wide_hidden"], cfg["mlp_depth"], cfg["mlp_temb"]).to(device)}
    m["n_params"] = {k: n_params(b()) for k, b in builders.items()}
    train_sets = {}

    def run(arch, coupling="independent", t_scheme="uniform", n=60_000, batch=None):
        batch = batch or cfg["batch"]
        name = f"mnist_{arch}_{coupling}_{t_scheme}_n{n}_b{batch}"
        if n not in train_sets:
            train_sets[n] = subset(xtr, ytr, n)[0]
        x_train = train_sets[n]
        model, history = get_run(name, builders[arch], x_train.to(device), x_test_loss, out, retrain,
                                 coupling=coupling, t_scheme=t_scheme, steps=cfg["steps"], batch=batch,
                                 lr=cfg["lr"], eval_every=cfg["eval_every"])
        ev = evaluate_mnist(name, model, x_train, clf, feat_ref, x_ref, x0, cfg, out, device)
        m["runs"][name] = {"arch": arch, "coupling": coupling, "t_scheme": t_scheme, "n_train": len(x_train),
                           "batch": batch, "final_loss": {"train": history["train"][-1], "test": history["test"][-1]},
                           **ev["summary"]}
        return {"name": name, "model": model, "history": history, "ev": ev}

    # M4: architecture (decides the main network).
    full = cfg["memo_sizes"][-1]  # largest training set (all 60k images in the full config)
    arch_runs = {a: run(a, n=full) for a in ARCHS}
    arch_small = {a: run(a, n=cfg["arch_memo_size"]) for a in ARCHS}
    kid_at_max = {a: r["ev"]["summary"]["kid"][str(cfg["nfe_list"][-1])][0] for a, r in arch_runs.items()}
    main = main_arch or min(kid_at_max, key=kid_at_max.get)
    m["main_arch"] = main
    print(f"  main architecture: {main} (KID at NFE {cfg['nfe_list'][-1]}: {kid_at_max})")

    # M1: coupling; M2: time sampling; M3: training-set size.
    base = arch_runs[main]
    ot = run(main, coupling="ot", n=full)
    logit = run(main, t_scheme="logit_normal", n=full)
    memo = {n: (base if n == full else arch_small[main] if n == cfg["arch_memo_size"] else run(main, n=n))
            for n in cfg["memo_sizes"]}

    # OT pairing diagnostic vs batch size: 2-D toy vs 784-D MNIST (training-free).
    def moons_batch(b, gen):
        return torch.from_numpy(two_moons(b, seed=int(torch.randint(0, 2**31 - 1, (1,), generator=gen))))
    def mnist_batch(b, gen):
        return xtr[torch.randint(0, len(xtr), (b,), generator=gen)]
    m["ot_pairing_gain"] = {"toy": ot_pairing_gain(moons_batch, (2,), cfg["ot_batch_sizes"]),
                            "mnist": ot_pairing_gain(mnist_batch, (784,), cfg["ot_batch_sizes"], n_rep=5)}

    # Loss vs t for M2.
    t_grid = np.linspace(0.02, 0.98, 17)
    m["loss_vs_t"] = {"t": t_grid.tolist()}
    for key, r in (("uniform", base), ("logit_normal", logit)):
        gt = torch.Generator().manual_seed(7)
        with torch.no_grad():
            m["loss_vs_t"][key] = [np.mean([cfm_loss(r["model"], x_test_loss[i:i + 500],
                                                     t=torch.full((500,), float(t), device=device),
                                                     generator=gt)[0].mean().item() for i in range(0, 1000, 500)])
                                   for t in t_grid]

    mnist_figures(cfg, m, arch_runs, arch_small, base, ot, logit, memo, x0, device, figs)
    return m


def evaluate_mnist(name, model, x_train, clf, feat_ref, x_ref, x0, cfg, out, device):
    """KID vs NFE, class histogram, straightness and nearest-neighbor distances. Cached per run."""
    path = out / "evals" / f"{name}.pt"
    if path.exists():
        return torch.load(path, weights_only=False)
    t0 = time.time()
    summary, grids = {"kid": {}}, {}
    for nfe in cfg["nfe_list"]:
        s = sample(model, x0, nfe, "euler", batch=500)
        f, logits = embed(clf, s, device)
        summary["kid"][str(nfe)] = kid(feat_ref.numpy(), f.numpy(), subset_size=min(1000, len(s)))
        if nfe in cfg["grid_nfe"]:
            grids[nfe] = s[:16]
    final, feat_final, logits_final = s, f, logits
    summary["class_hist"] = class_histogram(logits_final)
    summary["straightness"] = straightness(model, x0[:500], batch=500)

    feat_train, _ = embed(clf, x_train, device)
    nn = {}
    for space, gen, test, ref in (("pixel", final, x_ref, x_train), ("feature", feat_final, feat_ref, feat_train)):
        d_gen, r_gen, idx_gen = nn_distances(gen, ref, device)
        d_test, r_test, _ = nn_distances(test, ref, device)
        nn[space] = {"d_gen": d_gen, "d_test": d_test, "ratio_gen": r_gen, "ratio_test": r_test, "idx_gen": idx_gen}
        summary[f"nn_{space}"] = {"median_d_gen": float(np.median(d_gen)), "median_d_test": float(np.median(d_test)),
                                  "median_ratio_gen": float(np.median(r_gen)),
                                  "median_ratio_test": float(np.median(r_test))}
    ev = {"summary": summary, "grids": grids, "final": final[:64], "nn": nn,
          "nn_train_images": x_train[torch.as_tensor(nn["pixel"]["idx_gen"][:64])]}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ev, path)
    print(f"  evaluated {name} in {time.time() - t0:.0f}s; KID@{cfg['nfe_list'][-1]} = "
          f"{summary['kid'][str(cfg['nfe_list'][-1])][0]:.4f}")
    return ev


def image_grid(imgs, nrow):
    """(N, 1, 28, 28) in [-1, 1] -> 2-D array tiled nrow wide, with a 2-pixel light gap."""
    imgs = imgs.clamp(-1, 1).add(1).div(2).squeeze(1).numpy()
    n = len(imgs); ncol = -(-n // nrow)
    canvas = np.ones((ncol * 30, nrow * 30))
    for k, im in enumerate(imgs):
        r, c = divmod(k, nrow)
        canvas[r * 30 + 1:r * 30 + 29, c * 30 + 1:c * 30 + 29] = 1 - im  # dark digits on light
    return canvas


def show(ax, canvas, title=None):
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title)


def kid_curve(ax, r, color, label, cfg):
    k = r["ev"]["summary"]["kid"]
    nfe = [int(n) for n in k]
    mean = np.array([k[str(n)][0] for n in nfe]); std = np.array([k[str(n)][1] for n in nfe])
    ax.plot(nfe, mean, marker="o", color=color, label=label)
    ax.fill_between(nfe, np.clip(mean - std, 1e-6, None), mean + std, color=color, alpha=0.15, lw=0)


def kid_axes(ax, m, title):
    """Log-log KID axes with the real-vs-real KID level (mean clipped at 0, plus 1 std): KID values
    near this line are indistinguishable from real data at this sample size."""
    mean, std = m["kid_train_vs_test_baseline"]
    level = max(mean, 0.0) + std
    if level > 0:
        ax.axhline(level, color=INK2, lw=1, ls="-.")
        ax.text(1, level, " real vs. real (mean + 1 std)", va="bottom", fontsize=7, color=INK2)
    ax.set(xscale="log", yscale="log", xlabel="network evaluations (NFE, Euler)", ylabel="KID (lower is better)",
           title=title)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.08))  # above the reference line, clear of the curves


def mnist_figures(cfg, m, arch_runs, arch_small, base, ot, logit, memo, x0, device, figs):
    last = cfg["nfe_list"][-1]
    arch_style = ARCH_STYLE
    others = [a for a in ARCHS if a != m["main_arch"]]  # non-main networks, shown beside the baseline

    def arch_color(a):  # the baseline owns blue; a non-main U-Net (only if an MLP won) falls back to gray
        return INK2 if arch_style[a][0] == BLUE else arch_style[a][0]

    # M4 architecture: KID vs NFE + samples.
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1.3, 1, 1, 1]})
    for a, r in arch_runs.items():
        kid_curve(axes[0], r, arch_style[a][0], f"{arch_style[a][1]} ({m['n_params'][a] / 1e6:.2f}M params)", cfg)
    kid_axes(axes[0], m, "KID vs. NFE by architecture")
    for ax, a in zip(axes[1:], ARCHS):
        show(ax, image_grid(arch_runs[a]["ev"]["final"][:36], 6), f"{arch_style[a][1]} samples (NFE {last})")
    save_fig(fig, figs, "mnist_arch")

    # M4 memorization at small n: d_gen vs d_test histograms per architecture.
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2))
    for ax, a in zip(axes, ARCHS):
        nn = arch_small[a]["ev"]["nn"]["pixel"]
        bins = np.linspace(0, max(nn["d_test"].max(), nn["d_gen"].max()), 40)
        ax.hist(nn["d_gen"], bins, color=arch_style[a][0], alpha=0.8, label="generated → nearest train")
        ax.hist(nn["d_test"], bins, histtype="step", color=INK, lw=1.4, label="test image → nearest train")
        ax.set(title=f"{arch_style[a][1]}, {cfg['arch_memo_size']} training images", xlabel="pixel L2 distance")
    axes[0].set_ylabel("count"); axes[0].legend()
    save_fig(fig, figs, "mnist_arch_memorization")

    # M1/M2: KID vs NFE for coupling and t sampling.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    kid_curve(axes[0], base, BLUE, BASELINE_LABEL, cfg); kid_curve(axes[0], ot, ORANGE, "OT", cfg)
    kid_axes(axes[0], m, "KID vs. NFE by coupling")
    kid_curve(axes[1], base, BLUE, BASELINE_LABEL, cfg); kid_curve(axes[1], logit, AQUA, "logit-normal t", cfg)
    kid_axes(axes[1], m, "KID vs. NFE by t distribution")
    save_fig(fig, figs, "mnist_kid_vs_nfe")

    # Sample grids vs NFE: independent vs OT (same noise).
    gn = cfg["grid_nfe"]
    fig, axes = plt.subplots(2, len(gn), figsize=(2.2 * len(gn), 4.8))
    for i, (r, lab) in enumerate(((base, "baseline\n(independent)"), (ot, "OT"))):
        for j, nfe in enumerate(gn):
            show(axes[i, j], image_grid(r["ev"]["grids"][nfe], 4), f"NFE {nfe}" if i == 0 else None)
        axes[i, 0].set_ylabel(lab, fontsize=10)
    fig.suptitle("MNIST samples vs. NFE (Euler, same noise in each position)", fontweight="bold")
    save_fig(fig, figs, "mnist_samples_nfe")

    # One trajectory noise -> digit for each coupling.
    frames = np.linspace(0, 100, 11).astype(int)
    fig, axes = plt.subplots(2, 1, figsize=(9, 2.4))
    for ax, (r, lab) in zip(axes, ((base, "baseline\n(independent)"), (ot, "OT"))):
        _, traj = integrate(r["model"], x0[:1].to(device), 100, "euler", return_traj=True)
        show(ax, image_grid(traj[frames, 0], len(frames)))
        ax.set_ylabel(lab, fontsize=9)
    axes[1].set_xticks(np.arange(len(frames)) * 30 + 14, [f"{f / 100:.1f}" for f in frames])
    axes[1].set_xlabel("t")
    save_fig(fig, figs, "mnist_trajectory")

    # Loss curves for M1/M2/M4.
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for r, color, lab in ([(base, BLUE, f"{BASELINE_LABEL}, {arch_style[m['main_arch']][1]}"),
                           (ot, ORANGE, "OT"), (logit, AQUA, "logit-normal t")]
                          + [(arch_runs[a], arch_color(a), arch_style[a][1]) for a in others]):
        h = r["history"]
        ax.plot(h["step"], h["train"], color=color, label=f"{lab} (train)")
        ax.plot(h["step"], h["test"], color=color, ls="--", label=f"{lab} (test)")
    ax.set(xlabel="optimizer step", ylabel="CFM loss (MSE per pixel)", title="MNIST: train vs. test CFM loss")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    save_fig(fig, figs, "mnist_loss_curves")

    # Loss vs t.
    fig, ax = plt.subplots(figsize=(5, 3.2))
    t = m["loss_vs_t"]["t"]
    ax.plot(t, m["loss_vs_t"]["uniform"], marker="o", color=BLUE, label=BASELINE_LABEL)
    ax.plot(t, m["loss_vs_t"]["logit_normal"], marker="o", color=AQUA, label="logit-normal t")
    ax.set(xlabel="t", ylabel="test CFM loss at fixed t", title="MNIST: test CFM loss vs. t")
    ax.legend()
    save_fig(fig, figs, "mnist_loss_vs_t")

    # OT pairing gain vs batch size, 2-D vs 784-D.
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for key, color, lab in (("toy", BLUE, "two moons (2-D)"), ("mnist", ORANGE, "MNIST (784-D)")):
        gain = m["ot_pairing_gain"][key]
        ax.plot(list(map(int, gain)), list(gain.values()), marker="o", color=color, label=lab)
    ax.axhline(1, color=INK2, lw=1, ls="-.")
    sizes_b = list(map(int, m["ot_pairing_gain"]["toy"]))
    ax.set_xscale("log"); ax.set_xticks(sizes_b, [str(b) for b in sizes_b]); ax.minorticks_off()
    ax.set(xlabel="minibatch size", ylabel="OT / independent  E‖x₁ − x₀‖²",
           title="OT-to-independent pair distance ratio vs. batch size", ylim=(0, 1.05))
    ax.legend()
    save_fig(fig, figs, "mnist_ot_batch")

    # M3 memorization: histograms (pixel and feature space) per training-set size.
    sizes = list(memo)
    fig, axes = plt.subplots(2, len(sizes), figsize=(3 * len(sizes), 5.2))
    for j, n in enumerate(sizes):
        for i, space in enumerate(("pixel", "feature")):
            nn = memo[n]["ev"]["nn"][space]; ax = axes[i, j]
            bins = np.linspace(0, max(nn["d_test"].max(), nn["d_gen"].max()), 40)
            ax.hist(nn["d_gen"], bins, color=BLUE, alpha=0.8, label="generated → nearest train")
            ax.hist(nn["d_test"], bins, histtype="step", color=INK, lw=1.4, label="test → nearest train")
            ax.set_title(f"n = {n:,}" if i == 0 else None)
            ax.set_xlabel(f"{space}-space distance")
        axes[0, j].legend(fontsize=6) if j == 0 else None
    axes[0, 0].set_ylabel("count"); axes[1, 0].set_ylabel("count")
    save_fig(fig, figs, "mnist_memorization_hist")

    # Generated samples above their nearest training images (smallest and largest n).
    picks = [sizes[0], sizes[-1]]
    fig, axes = plt.subplots(4, 1, figsize=(8, 4.2))
    for k, n in enumerate(picks):
        ev = memo[n]["ev"]
        show(axes[2 * k], image_grid(ev["final"][:12], 12))
        show(axes[2 * k + 1], image_grid(ev["nn_train_images"][:12], 12))
        axes[2 * k].set_ylabel(f"n={n:,}\ngenerated", fontsize=8)
        axes[2 * k + 1].set_ylabel("nearest\ntrain", fontsize=8)
    save_fig(fig, figs, "mnist_nn_pairs")

    # Summary vs training-set size: KID, distance ratio, loss gap (three panels, three measures).
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.4))
    kid_n = [memo[n]["ev"]["summary"]["kid"][str(last)][0] for n in sizes]
    axes[0].plot(sizes, kid_n, marker="o", color=BLUE)
    axes[0].set(xscale="log", xlabel="training images", ylabel=f"KID at NFE {last}",
                title="KID vs. training-set size")
    for space, ls in (("pixel", "-"), ("feature", "--")):
        ratio = [memo[n]["ev"]["summary"][f"nn_{space}"]["median_d_gen"] /
                 memo[n]["ev"]["summary"][f"nn_{space}"]["median_d_test"] for n in sizes]
        axes[1].plot(sizes, ratio, marker="o", ls=ls, color=BLUE, label=f"{space} space")
    axes[1].axhline(1, color=INK2, lw=1, ls="-.")
    axes[1].set(xscale="log", xlabel="training images", ylabel="median $d_{gen}$ / median $d_{test}$",
                title="Nearest-neighbor distance ratio vs. training-set size")
    axes[1].legend()
    for key, ls in (("train", "-"), ("test", "--")):
        axes[2].plot(sizes, [memo[n]["history"][key][-1] for n in sizes], marker="o", ls=ls, color=BLUE,
                     label=key)
    axes[2].set(xscale="log", xlabel="training images", ylabel="final CFM loss", title="Final CFM loss vs. training-set size")
    axes[2].legend()
    save_fig(fig, figs, "mnist_memorization_summary")

    # Class histograms of generated samples.
    fig, ax = plt.subplots(figsize=(8, 3.2))
    rows = ([(base, BLUE, BASELINE_LABEL), (ot, ORANGE, "OT"), (logit, AQUA, "logit-normal t")]
            + [(arch_runs[a], arch_color(a), arch_style[a][1]) for a in others])
    for r, color, lab in rows:
        ax.plot(range(10), r["ev"]["summary"]["class_hist"], marker="o", color=color, label=lab)
    ax.axhline(0.1, color=INK2, lw=1, ls="-.")
    ax.set(xticks=range(10), xlabel="predicted digit", ylabel="fraction of samples",
           title=f"Predicted-digit frequency of samples (NFE {last})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    save_fig(fig, figs, "mnist_class_hist")


# ============================================================================== main
def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", choices=["toy", "mnist", "all"], default="all")
    p.add_argument("--quick", action="store_true", help="tiny settings for a smoke test (writes to outputs_quick/)")
    p.add_argument("--retrain", action="store_true", help="ignore cached weights")
    p.add_argument("--main-arch", choices=list(ARCHS), default=None,
                   help="main MNIST network for M1-M3 (default: lower KID in the architecture experiment)")
    args = p.parse_args()

    toy_cfg, mnist_cfg = dict(TOY), dict(MNIST)
    if args.quick:
        toy_cfg.update(QUICK["toy"]); mnist_cfg.update(QUICK["mnist"])
        out = ROOT / "outputs_quick"; figs = out / "figs"
    else:
        out = ROOT / "outputs"; figs = ROOT / "latex" / "figs"
    out.mkdir(parents=True, exist_ok=True)

    metrics_path = out / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    config = {"toy": toy_cfg, "mnist": mnist_cfg}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    if args.experiment in ("toy", "all"):
        metrics["toy"] = run_toy(toy_cfg, out, figs, args.retrain)
        metrics_path.write_text(json.dumps(to_jsonable(metrics), indent=2))
    if args.experiment in ("mnist", "all"):
        metrics["mnist"] = run_mnist(mnist_cfg, out, figs, args.retrain, args.main_arch)
        metrics_path.write_text(json.dumps(to_jsonable(metrics), indent=2))
    print(f"wrote {metrics_path} and figures in {figs}")


if __name__ == "__main__":
    main()
