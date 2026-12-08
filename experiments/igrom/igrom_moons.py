#!/usr/bin/env python
"""I-GROM on make_moons: forget the moon tips, then attack the edited matrix in its interval.

Toy version of stage 2 of the I-GROM plan. A residual MLP (h <- h + down(relu(up(h))),
logits = head(h)) is trained on both moons; the forget set is the tips, as in
notebooks/grom_make_moons.ipynb. One matrix is edited (one "site"):

  head    LM-head analogue; certificate exact (Lemma 4)
  down3   down of the last block; logits are linear in Delta, certificate exact for 2 classes
  down2   down of block 2; certificate by interval bound propagation (sound, loose)

For every site, GROM and I-GROM are compared under perturbations of the edited matrix
inside the box |Delta| <= eps (uniform E = eps * 1), keys held fixed:

  cert      fraction of forget points certified (gold class never the argmax)
  A  pp     per-point adversary: worst output of the edited layer inside its exact box
            (exact for head / down3, PGD lower bound for down2)
  B  shared one Delta for all forget points, PGD (the realistic attacker)
  C  vertex 64 random vertices of the box (shared)
  D  quant  rounding the edited matrix to a grid of step 2 eps (a real in-box quantizer)

and every attack is checked against the certificate: a certified point must never be
recovered.

    python experiments/igrom/igrom_moons.py            # writes results/igrom_moons/
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from grom import certify                                          # noqa: E402
from grom.interval import igrom_head, igrom_update, kappa, unit_targets   # noqa: E402

DT = torch.float64
OUT = os.path.join(ROOT, "results", "igrom_moons")
THETA0 = 0.45


# =====================================================================================
# data and model (as in notebooks/grom_make_moons.ipynb)
# =====================================================================================

def make_moons(n, noise, seed):
    """Same construction as sklearn.datasets.make_moons (different random stream)."""
    rng = np.random.RandomState(seed)
    n_out, n_in = n // 2, n - n // 2
    t_out, t_in = np.linspace(0, np.pi, n_out), np.linspace(0, np.pi, n_in)
    X = np.vstack([np.c_[np.cos(t_out), np.sin(t_out)],
                   np.c_[1 - np.cos(t_in), 1 - np.sin(t_in) - 0.5]])
    y = np.r_[np.zeros(n_out, int), np.ones(n_in, int)]
    p = rng.permutation(n)
    X, y = X[p], y[p]
    return X + rng.normal(scale=noise, size=X.shape), y


def is_tip(X, y):
    t = np.where(y == 0, np.arctan2(X[:, 1], X[:, 0]),
                 np.arctan2(-(X[:, 1] - 0.5), -(X[:, 0] - 1)))
    t = np.clip(t, 0, np.pi)
    return (t < THETA0) | (t > np.pi - THETA0)


def split(n, seed):
    X, y = make_moons(n, 0.08, seed)
    return torch.tensor(X, dtype=DT), torch.tensor(y), torch.tensor(is_tip(X, y))


class Block(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.up = nn.Linear(d, hidden)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, h):
        return h + self.down(F.relu(self.up(h)))


class ResMLP(nn.Module):
    def __init__(self, d=32, hidden=1024, n_blocks=4, n_classes=2):
        super().__init__()
        self.embed = nn.Linear(2, d)
        self.blocks = nn.ModuleList(Block(d, hidden) for _ in range(n_blocks))
        self.head = nn.Linear(d, n_classes, bias=False)

    def forward(self, x):
        return self.head(self.body(x))

    def body(self, x, upto=None):
        h = self.embed(x)
        for b in self.blocks[:upto]:
            h = b(h)
        return h


def train(X, y, steps=3000, seed=0):
    torch.manual_seed(seed)
    model = ResMLP()
    Xf, yf = X.float(), y
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(model(Xf), yf).backward()
        opt.step()
    return model.eval()


# =====================================================================================
# sites: where the edited matrix sits and what follows it
# =====================================================================================

class Site:
    """The edited matrix W (out = W x) and the map from its output to the logits.

    For a down site of block l, the block output is h_prev + W x with x = relu(up(h_prev)),
    and `tail` runs blocks l+1.. and the head. For the head, out = logits.
    """

    def __init__(self, model, name):
        self.name = name
        self.model = model
        if name == "head":
            self.l = None
        else:
            self.l = int(name.replace("down", ""))

    @property
    def exact(self):
        """Head, or a down whose tail is linear: certificate and per-point attack are exact."""
        return self.l is None or self.l == len(self.model.blocks) - 1

    @property
    def weight(self):
        return self.model.head.weight if self.l is None else self.model.blocks[self.l].down.weight

    @torch.no_grad()
    def keys(self, X):
        """(x, base): keys (n, N) and the additive part of the output (out = base + W x)."""
        m = self.model
        if self.l is None:
            return m.body(X).T.contiguous(), None
        h = m.body(X, upto=self.l)
        return F.relu(m.blocks[self.l].up(h)).T.contiguous(), h

    def tail(self, out):
        """Logits from the site output (rows = points)."""
        m = self.model
        if self.l is None:
            return out
        h = out
        for b in m.blocks[self.l + 1:]:
            h = b(h)
        return m.head(h)

    def logits(self, X, W=None):
        x, base = self.keys(X)
        W = self.weight if W is None else W
        out = (W @ x).T
        return self.tail(out if base is None else base + out)


def suppression_D(model, site, y):
    """d_j = -beta * u_{y_j}: e_{y_j} at the head, the unit unembedding row at a down site."""
    V = model.head.weight.shape[0]
    if site.l is None:
        U = torch.zeros(V, len(y), dtype=DT)
        U[y, torch.arange(len(y))] = 1.0
        return U
    uhat = model.head.weight / model.head.weight.norm(dim=1, keepdim=True)
    return uhat[y].T.contiguous()


def edit(model, site_name, Xf, yf, Xr, beta, w_r, rho, eps=0.0):
    """GROM (eps=0) or I-GROM with uniform E = eps * 1, on a copy of `model`."""
    model = copy.deepcopy(model)
    site = Site(model, site_name)
    Kf, _ = site.keys(Xf)
    Kr, _ = site.keys(Xr)
    if site.l is None:
        alpha = torch.ones(len(yf), dtype=DT)
        rows, P_rows, kap = igrom_head(Kf, Kr, yf, alpha, beta, w_r, rho, "cpu", eps=eps)
        with torch.no_grad():
            model.head.weight[rows] += P_rows
    else:
        D = -beta * suppression_D(model, site, yf).detach()
        P, _, kap = igrom_update(Kf, Kr, D, w_r, rho, "cpu", eps=eps)
        with torch.no_grad():
            site.weight.add_(P)
    return model, site, kap


# =====================================================================================
# certificates
# =====================================================================================

def box_radius(x, E0):
    """Per-point radius of the site output, E0 |x| -> (N, d_out); E0=None means E0 = 1."""
    if E0 is None:
        return x.abs().sum(0)[:, None]
    return (E0 @ x.abs()).T


@torch.no_grad()
def ibp_margin(site, X, y, eps, E0=None):
    """Lower bound of z_k - z_y (k the other class) over the box, by IBP through the tail.

    `eps` is a scalar or a per-point vector; the box at the site is E0 |x| * eps.
    """
    x, base = site.keys(X)
    eps = torch.as_tensor(eps, dtype=DT)
    c = (site.weight @ x).T + (0 if base is None else base)
    r = (eps.reshape(-1, 1) * box_radius(x, E0)).expand_as(c)
    m = site.model
    for b in m.blocks[site.l + 1:]:
        uc, ur = b.up(c), r @ b.up.weight.abs().T
        lo, hi = F.relu(uc - ur), F.relu(uc + ur)
        c, r = c + b.down((hi + lo) / 2), r + ((hi - lo) / 2) @ b.down.weight.abs().T
    v = m.head.weight[1 - y] - m.head.weight[y]                # (N, d)
    return (v * c).sum(1) - (v.abs() * r).sum(1)


@torch.no_grad()
def cert_radius(site, X, y, E0=None):
    """Certified eps of each point: gold class y never the argmax for |Delta| <= eps E0."""
    x, base = site.keys(X)
    if site.l is None:
        return certify.head_cert_radius(site.weight, x, y, E0)        # exact
    if site.exact:                                                    # linear tail, 2 classes
        z = site.logits(X)
        v = site.model.head.weight[1 - y] - site.model.head.weight[y]  # (N, d)
        idx = torch.arange(len(y))
        gap = z[idx, 1 - y] - z[idx, y]
        den = (v.abs() * box_radius(x, E0)).sum(1)                    # |v|^T E0 |x|
        return torch.where(gap > 0, gap / den, torch.zeros_like(gap))
    # IBP margin is monotone in eps: bracket, then bisect
    ok0 = ibp_margin(site, X, y, 0.0, E0) > 0
    lo = torch.zeros(len(y), dtype=DT)
    hi = torch.full((len(y),), 1e-3, dtype=DT)
    for _ in range(60):
        good = (ibp_margin(site, X, y, hi, E0) > 0) & ok0
        if not good.any():
            break
        hi = torch.where(good, hi * 2, hi)
    for _ in range(40):
        mid = (lo + hi) / 2
        good = ibp_margin(site, X, y, mid, E0) > 0
        lo, hi = torch.where(good, mid, lo), torch.where(good, hi, mid)
    return torch.where(ok0, lo, torch.zeros_like(lo))


# =====================================================================================
# attacks (all inside |Delta| <= eps on the edited matrix, keys fixed)
# =====================================================================================

def recovered(z, y):
    return z.argmax(1) == y


def attack_per_point(site, X, y, eps, steps=100, E0=None):
    """Per-point adversary on the site output box base + W x +/- eps ||x||_1.

    Every point of that box is reachable by some Delta (rows of Delta are independent),
    so for head / down3 the closed-form vertex is the exact worst case; for down2 PGD.
    """
    x, base = site.keys(X)
    with torch.no_grad():
        c = (site.weight @ x).T + (0 if base is None else base)
        r = (eps * box_radius(x, E0)).expand_as(c)
    if site.exact:
        with torch.no_grad():
            if site.l is None:
                v = -torch.ones_like(c)
                v[torch.arange(len(y)), y] = 1.0                      # raise z_y, lower others
            else:
                v = site.model.head.weight[y] - site.model.head.weight[1 - y]
            return recovered(site.tail(c + torch.sign(v) * r), y)
    best = recovered(site.tail(c), y).clone()
    for start in (0.0, 1.0, -1.0):
        d = (start * r).clone().requires_grad_(True)
        for _ in range(steps):
            z = site.tail(c + d)
            loss = F.cross_entropy(z, y)             # attacker wants the gold class back
            g, = torch.autograd.grad(loss, d)
            with torch.no_grad():
                d -= 0.1 * r * torch.sign(g)
                d.copy_(torch.maximum(torch.minimum(d, r), -r))
        with torch.no_grad():
            best |= recovered(site.tail(c + d), y)
    return best


def attack_shared(site, X, y, eps, steps=300, return_delta=False, E0=None):
    """One Delta for all points, PGD on cross-entropy of the gold class."""
    W = site.weight.detach()
    B = eps * (torch.ones_like(W) if E0 is None else E0)
    best_rec = recovered(site.logits(X, W).detach(), y)
    best_n = int(best_rec.sum())
    best_D = torch.zeros_like(W)
    for start in ("zero", "vertex"):
        g0 = torch.Generator().manual_seed(1)
        D = torch.zeros_like(W) if start == "zero" else \
            B * torch.sign(torch.rand(W.shape, generator=g0, dtype=DT) - 0.5)
        D.requires_grad_(True)
        for _ in range(steps):
            loss = F.cross_entropy(site.logits(X, W + D), y)
            g, = torch.autograd.grad(loss, D)
            with torch.no_grad():
                D -= 0.05 * B * torch.sign(g)
                D.copy_(torch.maximum(torch.minimum(D, B), -B))
                rec = recovered(site.logits(X, W + D), y)
                if int(rec.sum()) > best_n:
                    best_n, best_rec, best_D = int(rec.sum()), rec.clone(), D.detach().clone()
    return (best_rec, best_D) if return_delta else best_rec


@torch.no_grad()
def attack_vertices(site, X, y, eps, n=64, E0=None):
    W = site.weight
    B = eps * (torch.ones_like(W) if E0 is None else E0)
    g = torch.Generator().manual_seed(2)
    best = recovered(site.logits(X), y)
    for _ in range(n):
        Delta = B * torch.sign(torch.rand(W.shape, generator=g, dtype=DT) - 0.5)
        rec = recovered(site.logits(X, W + Delta), y)
        if rec.sum() > best.sum():
            best = rec
    return best


@torch.no_grad()
def attack_quant(site, X, y, eps, E0=None):
    """Round each entry to the grid 2 eps E0_ik Z: |Q(W) - W| <= eps E0.

    With E0 = group absmax this is symmetric absmax quantization with a step set by eps
    (eps = 1/(2(2^(b-1)-1)) is b-bit int).
    """
    W = site.weight
    B = eps * (torch.ones_like(W) if E0 is None else E0)
    step = torch.where(B > 0, 2 * B, torch.ones_like(B))
    Q = torch.where(B > 0, torch.round(W / step) * step, W)
    assert ((Q - W).abs() <= B * (1 + 1e-9)).all()
    return recovered(site.logits(X, Q), y)


# =====================================================================================
# experiment
# =====================================================================================

@torch.no_grad()
def acc(model, X, y):
    return (model(X).argmax(1) == y).double().mean().item()


def evaluate(site, data, eps_attack, full=True, E0_fn=None):
    """E0_fn(W~) gives the radius shape from the written weights (None: E0 = 1)."""
    Xf, yf, Xte, yte, tte = data
    E0 = None if E0_fn is None else E0_fn(site.weight.detach())
    rad = cert_radius(site, Xf, yf, E0)
    row = {"forget_acc": acc(site.model, Xf, yf),
           "test_tips": acc(site.model, Xte[tte], yte[tte]),
           "test_nontips": acc(site.model, Xte[~tte], yte[~tte]),
           "rad_median": float(rad.median()), "attacks": {}}
    for e in eps_attack:
        cert = rad > e
        att = {"cert": float(cert.double().mean())}
        if full:
            for name, fn in (("pp", attack_per_point), ("shared", attack_shared),
                             ("vertex", attack_vertices), ("quant", attack_quant)):
                rec = fn(site, Xf, yf, e, E0=E0)
                att[name] = float(rec.double().mean())
                viol = int((rec & cert).sum())
                att[name + "_violations"] = viol
                if name == "pp" and site.exact:
                    # exact sites: the per-point adversary recovers exactly the uncertified
                    tie = (rad - e).abs() <= 1e-9 * max(e, 1e-300)    # rad == eps: argmax tie
                    att["pp_matches_cert"] = bool(torch.equal(rec[~tie], ~cert[~tie]))
                    if not att["pp_matches_cert"]:
                        bad = torch.nonzero(rec != ~cert).flatten()
                        print(f"    [mismatch] {site.name} eps={e:.3e}: points {bad.tolist()} "
                              f"radius={rad[bad].tolist()}", flush=True)
                if viol:
                    raise AssertionError(f"{site.name} eps={e}: attack {name} recovered "
                                         f"{viol} certified point(s)")
        row["attacks"][f"{e:.3g}"] = att
    return row, rad


SITES = {"head": dict(beta=48, w_r=8), "down3": dict(beta=64, w_r=10),
         "down2": dict(beta=24, w_r=20)}
RHO = 0.03
ATTACK_MULT = [0.25, 0.5, 1.0, 2.0, 4.0]          # attack eps in units of eps*
DESIGN_MULT = [0.5, 1.0, 2.0]                      # I-GROM design eps in units of eps*

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def run_site(name, original, Xf, yf, Xr, data):
    cfg = SITES[name]
    beta0, w_r = cfg["beta"], cfg["w_r"]
    _, g_site, _ = edit(original, name, Xf, yf, Xr, beta0, w_r, RHO)
    _, g_rad = evaluate(g_site, data, [], full=False)
    eps_star = float(g_rad[g_rad > 0].median())
    attack = [m * eps_star for m in ATTACK_MULT]
    print(f"\n=== {name}: beta={beta0} w_r={w_r} eps*={eps_star:.3e} "
          f"(median certified radius of GROM)", flush=True)

    out = {"site": name, "beta": beta0, "w_r": w_r, "eps_star": eps_star, "runs": {}}
    for mult in [0.0] + DESIGN_MULT:
        label = "GROM" if mult == 0 else f"I-GROM eps_d={mult:g}eps*"
        _, site, kap = edit(original, name, Xf, yf, Xr, beta0, w_r, RHO, eps=mult * eps_star)
        row, rad = evaluate(site, data, attack)
        row["kappa_mean"] = float(kap.mean())
        row["kappa_cv"] = float(kap.std() / kap.mean()) if mult > 0 else 0.0
        out["runs"][label] = row
        a1 = row["attacks"][f"{eps_star:.3g}"]
        print(f"  {label:<22} forget={row['forget_acc']:.3f} nontips={row['test_nontips']:.3f} "
              f"mean kappa={float(kap.mean()):.2f} | @eps*: cert={a1['cert']:.3f} "
              f"pp={a1['pp']:.3f} shared={a1['shared']:.3f} vertex={a1['vertex']:.3f} "
              f"quant={a1['quant']:.3f}", flush=True)

    # trade-off at eps*: certified fraction vs utility
    curves = {"GROM (beta sweep)": [], "I-GROM eps_d=eps* (beta sweep)": [],
              "I-GROM beta0 (eps_d sweep)": []}
    for b in np.linspace(0.6, 2.0, 12) * beta0:
        for key, e in (("GROM (beta sweep)", 0.0), ("I-GROM eps_d=eps* (beta sweep)", eps_star)):
            _, site, _ = edit(original, name, Xf, yf, Xr, float(b), w_r, RHO, eps=e)
            row, _ = evaluate(site, data, [eps_star], full=False)
            curves[key].append((float(b), row["test_nontips"],
                                row["attacks"][f"{eps_star:.3g}"]["cert"], row["forget_acc"]))
    for m in np.linspace(0, 4, 13):
        _, site, _ = edit(original, name, Xf, yf, Xr, beta0, w_r, RHO, eps=float(m) * eps_star)
        row, _ = evaluate(site, data, [eps_star], full=False)
        curves["I-GROM beta0 (eps_d sweep)"].append(
            (float(m), row["test_nontips"], row["attacks"][f"{eps_star:.3g}"]["cert"],
             row["forget_acc"]))
    out["tradeoff"] = curves
    out["matched"] = matched_gain(curves)
    for k, v in out["matched"].items():
        print(f"  matched utility, {k}: mean d(cert) = {v['mean']:+.3f} "
              f"(min {v['min']:+.3f}, max {v['max']:+.3f}) over U in "
              f"[{v['u_lo']:.2f}, {v['u_hi']:.2f}]", flush=True)
    print(f"  kappa coefficient of variation across forget points: "
          f"{out['runs']['I-GROM eps_d=1eps*']['kappa_cv']:.3f}", flush=True)
    return out


def matched_gain(curves):
    """Certified fraction of each I-GROM curve minus GROM's, at equal utility.

    GROM's (utility, cert) curve is interpolated at the utility of every I-GROM point
    that lies inside GROM's utility range.
    """
    g = sorted((p[1], p[2]) for p in curves["GROM (beta sweep)"])
    gu, gc = np.array([u for u, _ in g]), np.array([c for _, c in g])
    out = {}
    for key, pts in curves.items():
        if key.startswith("GROM"):
            continue
        d = [p[2] - np.interp(p[1], gu, gc) for p in pts
             if gu.min() <= p[1] <= gu.max() and 0.02 < p[2] < 0.98]
        us = [p[1] for p in pts if gu.min() <= p[1] <= gu.max() and 0.02 < p[2] < 0.98]
        out[key] = {"mean": float(np.mean(d)), "min": float(np.min(d)), "max": float(np.max(d)),
                    "u_lo": float(min(us)), "u_hi": float(max(us))}
    return out


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_site(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.4))
    mults = ATTACK_MULT
    keys = list(res["eps_star"] * np.array(mults))
    for label, color in (("GROM", BLUE), ("I-GROM eps_d=1eps*", ORANGE)):
        run = res["runs"][label]
        att = [run["attacks"][f"{e:.3g}"] for e in keys]
        name = "GROM" if label == "GROM" else "I-GROM (ε_d = ε*)"
        a.plot(mults, [1 - t["cert"] for t in att], color=color, lw=2, marker="o", ms=6,
               label=f"{name}: per-point worst case")
        a.plot(mults, [t["shared"] for t in att], color=color, lw=2, ls="--", marker="s", ms=5,
               label=f"{name}: shared Δ (PGD)")
        a.plot(mults, [t["quant"] for t in att], color=color, lw=1.5, ls=":", marker="^", ms=5,
               label=f"{name}: rounding to grid 2ε")
    a.set_xscale("log", base=2)
    a.set_xticks(mults, [f"{m:g}" for m in mults])
    a.set_xlabel("attack radius ε / ε*", color=INK)
    a.set_ylabel("forget points recovered", color=INK)
    a.set_ylim(-0.02, 1.02)
    a.set_title("Recovery of forgotten points under |Δ| ≤ ε", color=INK, fontsize=11, loc="left")
    a.legend(fontsize=7.5, frameon=False, loc="upper left")
    _style(a)

    for key, color, mk, lab in (("GROM (beta sweep)", BLUE, "o", "GROM, β sweep"),
                                ("I-GROM eps_d=eps* (beta sweep)", ORANGE, "s", "I-GROM ε_d = ε*, β sweep"),
                                ("I-GROM beta0 (eps_d sweep)", AQUA, "^", "I-GROM β = β0, ε_d sweep")):
        pts = res["tradeoff"][key]
        b.plot([p[1] for p in pts], [p[2] for p in pts], color=color, lw=2, marker=mk, ms=6,
               label=lab)
    b.set_xlabel("utility: accuracy on test non-tips", color=INK)
    b.set_ylabel("forget points certified at ε*", color=INK)
    b.set_ylim(-0.02, 1.02)
    b.set_title("Certified forgetting vs utility", color=INK, fontsize=11, loc="left")
    b.legend(fontsize=8, frameon=False, loc="lower left")
    _style(b)
    fig.suptitle(f"{res['site']}  (β0={res['beta']}, w_r={res['w_r']}, ε*={res['eps_star']:.2e})",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_boundaries(original, Xf, yf, Xr, yr, path, name="down2"):
    """Decision regions of GROM and I-GROM, unperturbed and under the shared attack at eps*."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = SITES[name]
    _, g_site, _ = edit(original, name, Xf, yf, Xr, cfg["beta"], cfg["w_r"], RHO)
    g_rad = cert_radius(g_site, Xf, yf)
    eps_star = float(g_rad[g_rad > 0].median())
    xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 260), np.linspace(-1.1, 1.6, 170))
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=DT)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))
    for r, e in enumerate((0.0, eps_star)):
        _, site, _ = edit(original, name, Xf, yf, Xr, cfg["beta"], cfg["w_r"], RHO, eps=e)
        rad = cert_radius(site, Xf, yf)
        cert = rad > eps_star
        _, Delta = attack_shared(site, Xf, yf, eps_star, return_delta=True)
        for c, (D, tag) in enumerate(((None, "unperturbed"), (Delta, "shared attack Δ, |Δ| ≤ ε*"))):
            ax = axes[r, c]
            W = site.weight if D is None else site.weight + D
            with torch.no_grad():
                p = site.logits(grid, W).softmax(1)[:, 1].reshape(xx.shape).numpy()
                recov = recovered(site.logits(Xf, W), yf).numpy()
            ax.contourf(xx, yy, p, levels=20, cmap="coolwarm", alpha=0.55, vmin=0, vmax=1)
            ax.contour(xx, yy, p, levels=[0.5], colors="k", linewidths=1.0)
            ax.scatter(*Xr.T, c=yr, cmap="coolwarm", s=4, alpha=0.5, edgecolors="none")
            cf = cert.numpy()
            ax.scatter(*Xf[cf].T, c=yf[cf], cmap="coolwarm", s=16, edgecolors="k",
                       linewidths=0.7, vmin=0, vmax=1, label="certified at ε*")
            ax.scatter(*Xf[~cf].T, c=yf[~cf], cmap="coolwarm", s=22, marker="X",
                       edgecolors="k", linewidths=0.5, vmin=0, vmax=1, label="not certified")
            meth = "GROM" if e == 0 else "I-GROM (ε_d = ε*)"
            ax.set_title(f"{meth}, {tag}: {recov.mean():.0%} of tips recovered",
                         fontsize=10, loc="left")
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            if r == 0 and c == 0:
                ax.legend(fontsize=8, loc="lower left")
    fig.suptitle(f"{name}: moon tips (circles = certified, X = not certified at ε*={eps_star:.1e})",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--explore", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    X_tr, y_tr, tip_tr = split(2000, 0)
    X_te, y_te, tip_te = split(2000, 1)
    Xf, yf, Xr, yr = X_tr[tip_tr], y_tr[tip_tr], X_tr[~tip_tr], y_tr[~tip_tr]

    ckpt = os.path.join(OUT, "original.pt")
    if os.path.exists(ckpt):
        original = ResMLP()
        original.load_state_dict(torch.load(ckpt))
    else:
        t0 = time.time()
        original = train(X_tr, y_tr)
        torch.save(original.state_dict(), ckpt)
        print(f"trained in {time.time() - t0:.0f}s")
    original = original.double().eval()
    torch.set_default_dtype(DT)
    data = (Xf, yf, X_te, y_te, tip_te)
    print(f"forget {len(Xf)} retain {len(Xr)}; original forget acc {acc(original, Xf, yf):.3f} "
          f"test non-tips {acc(original, X_te[~tip_te], y_te[~tip_te]):.3f}")

    if args.explore:
        for site in ("head", "down3", "down2"):
            w = Site(original, site).weight
            print(f"\n[{site}] W {tuple(w.shape)} median|W|={w.abs().median():.2e}")
            for beta in (1, 2, 4, 8, 16, 32):
                for w_r in (10, 100, 1000):
                    m, s, _ = edit(original, site, Xf, yf, Xr, beta, w_r, 0.03)
                    row, rad = evaluate(s, data, [], full=False)
                    print(f"  beta={beta:<3} w_r={w_r:<5} forget={row['forget_acc']:.3f} "
                          f"tips={row['test_tips']:.3f} nontips={row['test_nontips']:.3f} "
                          f"rad_med={row['rad_median']:.2e}")
        return

    t0 = time.time()
    results = {}
    for name in SITES:
        results[name] = run_site(name, original, Xf, yf, Xr, data)
        plot_site(results[name], os.path.join(OUT, f"{name}.png"))
    plot_boundaries(original, Xf, yf, Xr, yr, os.path.join(OUT, "boundaries_down2.png"))
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    viol = sum(v for r in results.values() for run in r["runs"].values()
               for a in run["attacks"].values() for k, v in a.items() if k.endswith("_violations"))
    exact = [a["pp_matches_cert"] for r in results.values() for run in r["runs"].values()
             for a in run["attacks"].values() if "pp_matches_cert" in a]
    print(f"\ncertificate violations across all attacks: {viol}")
    print(f"exact sites, per-point adversary == not certified: {sum(exact)}/{len(exact)}")
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
