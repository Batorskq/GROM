#!/usr/bin/env python
"""Two extensions of I-GROM on the make_moons toy: non-uniform radii and a margin target.

Stage 2 showed that with uniform E = eps * 1, I-GROM is close to GROM with a larger beta
at matched utility: kappa_j = eps ||u_j||_1 ||x_j||_1 hardly varies across points. Here:

1. Radius shapes E = eps * E0(W~), computed from the written weights W~ = W + P:
     uniform   E0 = 1
     relative  E0 = |W~|                       (perturbation proportional to the weight)
     absmax    E0 = group absmax of |W~|       (symmetric absmax quantization; eps sets the step)
   I-GROM solves with E0 taken from W + P_GROM (one refinement, spec 7.2).

2. Margin target (MT). The certificate is about the logit margin m_j = z_k - z_g, not about
   the shift along the suppression direction. MT is I-GROM with
     direction  uhat_j = v_j / ||v_j||, v_j = d m_j / d o (o = output of the edited matrix)
     length     t_j    = the worst-case margin deficit (tau - m_j + |v_j|^T E |x_j|) / ||v_j||
   so points far from certified get a long target and certified ones none. The
   |v|^T E |x| / ||v|| part is exactly I-GROM's kappa_j along uhat_j. Least squares misses
   targets, so the deficit is re-measured on the edited model and added to t_j, K times
   (each round is one more closed-form solve, still gradient-free in the weights).
   MT0 is the same with E = 0 inside the target (margin only, no interval).

Methods are compared at matched utility against GROM's beta sweep, for every site and
radius shape, at eps* = the median certified radius of GROM at its operating point under
that shape. Full attacks are run on one operating point per method to check soundness.

    python experiments/igrom/igrom_moons_ext.py      # writes results/igrom_moons/ext_*
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import igrom_moons as M                                            # noqa: E402
from grom import radii                                             # noqa: E402
from grom.interval import kappa as kappa_fn, unit_targets          # noqa: E402
from grom.solver import solve_update                               # noqa: E402

DT = torch.float64
RHO = 0.03
K_ROUNDS = 3


def shapes_for(site_name):
    group = 8 if site_name == "head" else 64
    return {
        "uniform": None,
        "relative": lambda W: W.abs(),
        "absmax": lambda W, g=group: radii.group_absmax(W, g),
    }


# =====================================================================================
# methods
# =====================================================================================

def keys(site, Xf, Xr):
    Kf, _ = site.keys(Xf)
    Kr, _ = site.keys(Xr)
    return Kf, Kr


def write(site, W0, P):
    with torch.no_grad():
        site.weight.copy_(W0 + P)


def suppression_target(site, yf, beta):
    return -beta * M.suppression_D(site.model, site, yf).detach()


def run_grom(original, name, Xf, yf, Xr, beta, w_r, **_):
    model = copy.deepcopy(original)
    site = M.Site(model, name)
    Kf, Kr = keys(site, Xf, Xr)
    W0 = site.weight.detach().clone()
    write(site, W0, solve_update(Kf, Kr, w_r, RHO, "cpu", D=suppression_target(site, yf, beta)))
    return site, {}


def run_igrom(original, name, Xf, yf, Xr, beta, w_r, eps_d, E0_fn, **_):
    """I-GROM with E = eps_d * E0(W + P_GROM): suppression direction, kappa_j added."""
    model = copy.deepcopy(original)
    site = M.Site(model, name)
    Kf, Kr = keys(site, Xf, Xr)
    W0 = site.weight.detach().clone()
    D = suppression_target(site, yf, beta)
    P = solve_update(Kf, Kr, w_r, RHO, "cpu", D=D)                  # GROM, to set E
    E = eps_d * (torch.ones_like(W0) if E0_fn is None else E0_fn(W0 + P))
    U, _, _ = unit_targets(D)
    kap = kappa_fn(U, Kf, E)
    write(site, W0, solve_update(Kf, Kr, w_r, RHO, "cpu", D=D + U * kap))
    return site, {"kappa_cv": float(kap.std() / kap.mean())}


def margin_geometry(site, Xf, yf):
    """(o, v, m): site output o (N, d_out), margin gradient v = dm/do (N, d_out), margin m.

    m_j = z_k - z_g with k the other class. Exact (constant v) for head / down3,
    a linearisation at the current output for down2.
    """
    x, base = site.keys(Xf)
    o = ((site.weight @ x).T + (0 if base is None else base)).detach().requires_grad_(True)
    z = site.tail(o)
    idx = torch.arange(len(yf))
    m = z[idx, 1 - yf] - z[idx, yf]
    v, = torch.autograd.grad(m.sum(), o)
    return o.detach(), v.detach(), m.detach()


def worst_margin(site, Xf, yf, E0):
    """Certified lower bound of the margin over |Delta| <= E0 (E0 already scaled)."""
    x, _ = site.keys(Xf)
    if site.exact:
        _, v, m = margin_geometry(site, Xf, yf)
        return m - (v.abs() * M.box_radius(x, E0)).sum(1)
    return M.ibp_margin(site, Xf, yf, 1.0, E0)


def run_margin(original, name, Xf, yf, Xr, tau, w_r, eps_d, E0_fn, interval=True, **_):
    """Margin target: t_j = worst-case margin deficit along the margin gradient."""
    model = copy.deepcopy(original)
    site = M.Site(model, name)
    Kf, Kr = keys(site, Xf, Xr)
    W0 = site.weight.detach().clone()
    _, v, _ = margin_geometry(site, Xf, yf)                         # directions fixed at W
    vn = v.norm(dim=1).clamp_min(1e-12)
    U = (v / vn[:, None]).T                                         # (d_out, s)
    t = torch.zeros(len(yf), dtype=DT)
    P = torch.zeros_like(W0)
    for _ in range(K_ROUNDS):
        if interval:
            E = eps_d * (torch.ones_like(W0) if E0_fn is None else E0_fn(W0 + P))
        else:
            E = torch.zeros_like(W0)
        deficit = (tau - worst_margin(site, Xf, yf, E)).clamp_min(0)
        t = t + deficit / vn
        P = solve_update(Kf, Kr, w_r, RHO, "cpu", D=U * t)
        write(site, W0, P)
    return site, {"t_cv": float(t.std() / t.mean()), "t_zero": float((t == 0).double().mean())}


METHODS = {
    "GROM": (run_grom, "beta"),
    "I-GROM": (run_igrom, "beta"),
    "MT0 (margin, no interval)": (run_margin, "tau"),
    "MT (margin + interval)": (run_margin, "tau"),
}


# =====================================================================================
# experiment
# =====================================================================================

def sweep_values(method, beta0):
    if METHODS[method][1] == "beta":
        return list(np.linspace(0.6, 2.0, 12) * beta0)
    return list(np.linspace(-4, 40, 12))                           # tau, logit units


def one(method, original, name, data, Xr, knob, w_r, eps_d, E0_fn, eps_attack, full=False):
    fn, kind = METHODS[method]
    kw = dict(w_r=w_r, eps_d=eps_d, E0_fn=E0_fn)
    kw["beta" if kind == "beta" else "tau"] = knob
    if method.startswith("MT0"):
        kw["interval"] = False
    Xf, yf = data[0], data[1]
    site, extra = fn(original, name, Xf, yf, Xr, **kw)
    row, rad = M.evaluate(site, data, eps_attack, full=full, E0_fn=E0_fn)
    row.update(extra)
    row["knob"] = float(knob)
    return row


def run(original, data, Xr):
    results = {}
    for name, cfg in M.SITES.items():
        beta0, w_r = cfg["beta"], cfg["w_r"]
        for shape, E0_fn in shapes_for(name).items():
            t0 = time.time()
            Xf, yf = data[0], data[1]
            g_site, _ = run_grom(original, name, Xf, yf, Xr, beta0, w_r)
            E0 = None if E0_fn is None else E0_fn(g_site.weight.detach())
            rad = M.cert_radius(g_site, Xf, yf, E0)
            eps_star = float(rad[rad > 0].median())
            key = f"{name}/{shape}"
            res = {"eps_star": eps_star, "curves": {}}
            for method in METHODS:
                pts = []
                for k in sweep_values(method, beta0):
                    r = one(method, original, name, data, Xr, k, w_r, eps_star, E0_fn, [eps_star])
                    pts.append(r)
                res["curves"][method] = pts
            res["matched"] = matched(res["curves"], eps_star)
            res["soundness"] = soundness(original, name, data, Xr, w_r, eps_star, E0_fn, res)
            results[key] = res
            line = "  ".join(f"{m.split(' ')[0]} " + "/".join(f"{x:+.3f}" for x in v["at"].values())
                             for m, v in res["matched"].items())
            print(f"[{time.time() - t0:4.0f}s] {key:<15} eps*={eps_star:.2e}  d(cert) at U=.93/.95/.97: {line}",
                  flush=True)
    return results


def _curve(pts, eps_star):
    k = f"{eps_star:.3g}"
    return [(p["test_nontips"], p["attacks"][k]["cert"]) for p in pts]


U_LEVELS = (0.93, 0.95, 0.97)


def cert_at(pts, eps_star, u):
    """Certified fraction interpolated at utility u (nan outside the curve's range)."""
    c = sorted(_curve(pts, eps_star))
    us, cs = np.array([a for a, _ in c]), np.array([b for _, b in c])
    return float(np.interp(u, us, cs)) if us.min() <= u <= us.max() else float("nan")


def matched(curves, eps_star):
    """Certified fraction minus GROM's at fixed utility levels (the steep end near U = 1,
    where interpolation is noise, is left out)."""
    out = {}
    for method, pts in curves.items():
        if method == "GROM":
            continue
        d = {f"{u:.2f}": cert_at(pts, eps_star, u) - cert_at(curves["GROM"], eps_star, u)
             for u in U_LEVELS}
        vals = [v for v in d.values() if v == v]
        out[method] = {"at": d, "mean": float(np.mean(vals)) if vals else float("nan")}
    return out


def soundness(original, name, data, Xr, w_r, eps_star, E0_fn, res):
    """Full attacks on each method at the sweep point closest to utility 0.95."""
    out = {}
    for method, pts in res["curves"].items():
        best = min(pts, key=lambda p: abs(p["test_nontips"] - 0.95))
        row = one(method, original, name, data, Xr, best["knob"], w_r, eps_star, E0_fn,
                  [eps_star], full=True)
        a = row["attacks"][f"{eps_star:.3g}"]
        out[method] = {"knob": best["knob"], "utility": row["test_nontips"],
                       "forget_acc": row["forget_acc"], **a}
    return out


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"GROM": M.BLUE, "I-GROM": M.ORANGE, "MT0 (margin, no interval)": M.AQUA,
              "MT (margin + interval)": "#6250d6"}
    marks = {"GROM": "o", "I-GROM": "s", "MT0 (margin, no interval)": "^",
             "MT (margin + interval)": "D"}
    sites = list(M.SITES)
    shapes = ["uniform", "relative", "absmax"]
    fig, axes = plt.subplots(len(sites), len(shapes), figsize=(14, 11), sharey=True)
    for i, s in enumerate(sites):
        for j, sh in enumerate(shapes):
            ax = axes[i, j]
            res = results[f"{s}/{sh}"]
            for method, pts in res["curves"].items():
                c = sorted(_curve(pts, res["eps_star"]))
                ax.plot([u for u, _ in c], [v for _, v in c], color=colors[method], lw=2,
                        marker=marks[method], ms=5, label=method)
            ax.set_xlim(0.8, 1.005)
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"{s}, E0 = {sh}   (ε* = {res['eps_star']:.1e})", fontsize=10, loc="left",
                         color=M.INK)
            if i == len(sites) - 1:
                ax.set_xlabel("utility: accuracy on test non-tips", color=M.INK)
            if j == 0:
                ax.set_ylabel("forget points certified at ε*", color=M.INK)
            M._style(ax)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.suptitle("Certified forgetting vs utility: GROM, I-GROM, margin target (MT0 / MT)",
                 x=0.01, ha="left", fontsize=12, color=M.INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    torch.manual_seed(0)
    X_tr, y_tr, tip_tr = M.split(2000, 0)
    X_te, y_te, tip_te = M.split(2000, 1)
    Xf, yf, Xr = X_tr[tip_tr], y_tr[tip_tr], X_tr[~tip_tr]
    original = M.ResMLP()
    original.load_state_dict(torch.load(os.path.join(M.OUT, "original.pt")))
    original = original.double().eval()
    torch.set_default_dtype(DT)
    data = (Xf, yf, X_te, y_te, tip_te)

    t0 = time.time()
    results = run(original, data, Xr)
    with open(os.path.join(M.OUT, "ext_results.json"), "w") as f:
        json.dump(results, f, indent=1)
    plot(results, os.path.join(M.OUT, "ext_tradeoff.png"))

    print("\nsoundness at utility ~0.95 (cert / per-point / shared PGD / quant, violations):")
    viol = 0
    for key, res in results.items():
        for method, a in res["soundness"].items():
            v = sum(val for k, val in a.items() if k.endswith("_violations"))
            viol += v
            print(f"  {key:<15} {method:<26} U={a['utility']:.3f} cert={a['cert']:.3f} "
                  f"pp={a['pp']:.3f} shared={a['shared']:.3f} quant={a['quant']:.3f} viol={v}"
                  + ("" if a.get("pp_matches_cert", True) else "  PP!=CERT"))
    print(f"\ntotal certificate violations: {viol}   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
