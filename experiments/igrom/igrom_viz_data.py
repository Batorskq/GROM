#!/usr/bin/env python
"""Export the per-point data behind the I-GROM explainer page (head site, uniform E).

For every forget point and three edits (GROM beta0, I-GROM eps_d = eps*, GROM with the
beta that matches I-GROM's utility) it stores the forgetting margin f = z_other - z_gold
and its worst-case slope w = rho_other + rho_gold, so that under |Delta| <= eps the
margin lies exactly in [f - eps w, f + eps w] (Lemma 4). Curves come from the stage-2
and extension results.

    python experiments/igrom/igrom_viz_data.py    # -> results/igrom_moons/viz_data.json
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import igrom_moons as M                                            # noqa: E402

DT = torch.float64


def point_data(site, Xf, yf):
    x, _ = site.keys(Xf)
    with torch.no_grad():
        z = site.weight @ x                                        # (2, N)
        idx = torch.arange(len(yf))
        f = z[1 - yf, idx] - z[yf, idx]
        w = 2 * x.abs().sum(0)                                     # rho_k + rho_g with E0 = 1
    return f, w


def main():
    X_tr, y_tr, tip_tr = M.split(2000, 0)
    X_te, y_te, tip_te = M.split(2000, 1)
    Xf, yf, Xr, yr = X_tr[tip_tr], y_tr[tip_tr], X_tr[~tip_tr], y_tr[~tip_tr]
    original = M.ResMLP()
    original.load_state_dict(torch.load(os.path.join(M.OUT, "original.pt")))
    original = original.double().eval()
    torch.set_default_dtype(DT)

    beta0, w_r = M.SITES["head"]["beta"], M.SITES["head"]["w_r"]
    _, g, _ = M.edit(original, "head", Xf, yf, Xr, beta0, w_r, M.RHO)
    f, w = point_data(g, Xf, yf)
    rad = torch.where(f > 0, f / w, torch.zeros_like(f))
    eps_star = float(rad[rad > 0].median())

    def util(site):
        return M.acc(site.model, X_te[~tip_te], y_te[~tip_te])

    _, ig, kap = M.edit(original, "head", Xf, yf, Xr, beta0, w_r, M.RHO, eps=eps_star)
    u_target = util(ig)
    lo, hi = beta0, 3 * beta0                                       # utility falls with beta
    for _ in range(40):
        mid = (lo + hi) / 2
        _, s, _ = M.edit(original, "head", Xf, yf, Xr, mid, w_r, M.RHO)
        lo, hi = (mid, hi) if util(s) > u_target else (lo, mid)
    beta_m = (lo + hi) / 2
    _, gm, _ = M.edit(original, "head", Xf, yf, Xr, beta_m, w_r, M.RHO)

    models = {}
    for key, site, label, beta in (("grom", g, "GROM", beta0), ("igrom", ig, "I-GROM", beta0),
                                   ("grom_big", gm, "GROM, larger beta", beta_m)):
        f, w = point_data(site, Xf, yf)
        models[key] = {"label": label, "beta": beta, "utility": util(site),
                       "forget_acc": M.acc(site.model, Xf, yf),
                       "f": [round(v, 4) for v in f.tolist()],
                       "w": [round(v, 4) for v in w.tolist()]}
        print(f"{label:<20} beta={beta:.2f} utility={models[key]['utility']:.3f}")

    with open(os.path.join(M.OUT, "results.json")) as fh:
        st2 = json.load(fh)["head"]
    with open(os.path.join(M.OUT, "ext_results.json")) as fh:
        ext = json.load(fh)

    attacks = {}
    for key, run in (("grom", "GROM"), ("igrom", "I-GROM eps_d=1eps*")):
        attacks[key] = [{"mult": m, **st2["runs"][run]["attacks"][f"{m * st2['eps_star']:.3g}"]}
                        for m in M.ATTACK_MULT]
    tradeoff = {k: [{"u": p[1], "c": p[2]} for p in v] for k, v in st2["tradeoff"].items()}
    extension = {k: {m: v["at"] for m, v in r["matched"].items()} for k, r in ext.items()}

    out = {
        "eps_star": eps_star,
        "points": {"x": [round(v, 4) for v in Xf[:, 0].tolist()],
                   "y": [round(v, 4) for v in Xf[:, 1].tolist()],
                   "gold": yf.tolist()},
        "retain": {"x": [round(v, 3) for v in Xr[::2, 0].tolist()],
                   "y": [round(v, 3) for v in Xr[::2, 1].tolist()],
                   "gold": yr[::2].tolist()},
        "kappa": [round(v, 4) for v in kap.tolist()],
        "models": models, "attacks": attacks, "tradeoff": tradeoff, "extension": extension,
    }
    path = os.path.join(M.OUT, "viz_data.json")
    with open(path, "w") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"eps*={eps_star:.4f}  -> {path} ({os.path.getsize(path) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
