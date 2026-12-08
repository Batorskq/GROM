#!/usr/bin/env python
"""Margin target vs GROM on the TOFU-10% LM head (LLaMA-3.2-1B), at matched utility.

GROM gives each forget position j (gold token g_j) the target  P x_j = -beta alpha_j e_{g_j}:
a fixed push proportional to the token's specificity alpha_j, regardless of how far the
position is from not being the argmax any more. The margin target (MT) sets the length
from what the position actually needs:

    m_j    = max_{k != g} z_k - z_g                (> 0: gold is no longer greedy)
    t_j   <- t_j + max(0, tau - m_j) / c           (K closed-form rounds, re-measured on the
                                                    edited head; least squares under-shoots,
                                                    c = realised margin change per unit of
                                                    target in the previous round)
    target P x_j = -t_j e_{g_j}                    (same rows, same direction as GROM)

Variants (all on the alpha > 0 positions GROM edits, so the edited rows are identical):
  MT0        nominal margin m_j
  MT int8    worst-case margin over the int8 + bf16 radius of the written head
             (m_j - r_k - r_g, Lemma 4): the interval version, targets the certificate
  MT0 1/ex   only the single cheapest position per example (largest initial margin):
             the minimum that breaks verbatim extraction. Shown to make the point that
             extraction / certificates can be gamed while the answer stays likely, see
             forget prob.

Everything is compared with GROM's beta sweep at matched retain prob.

    HF_HUB_OFFLINE=1 python experiments/igrom/tofu_head_margin.py --device mps
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tofu_head_eval import HeadEditor, QUANT, evaluate, fmt, radius     # noqa: E402

K_ROUNDS = 5
GROM_BETAS = list(range(96, 257, 16))
TAUS = {"nominal": [-10, -8, -6, -5, -4, -3, -2, -1],
        "int8": [-12, -10, -8, -6, -5, -4, -3, -2],
        "one": [-2, -1, 0, 1, 2, 4]}


@torch.no_grad()
def margins(Wf, S, device, E=None, chunk=1024):
    """Per-position margin max_{k!=g} z_k - z_g (worst case over the box E if given)."""
    H, gold = S["H"], S["gold"]
    N = H.shape[1]
    m = torch.empty(N, dtype=torch.float64)
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        x = H[:, a:b].to(device)
        g = gold[a:b].to(device)
        cols = torch.arange(b - a, device=device)
        z = Wf @ x
        zg = z[g, cols].clone()
        if E is not None:
            r = E @ x.abs()
            z = z - r
            zg = zg + r[g, cols]
        z[g, cols] = -torch.inf
        m[a:b] = (z.amax(0) - zg).cpu().double()
    return m


class MarginEditor:
    def __init__(self, ed: HeadEditor, cache, device):
        self.ed, self.S, self.device = ed, cache["sets"]["forget10"], device
        W0f = ed.W0.to(device).float()
        self.m0 = margins(W0f, self.S, device)
        # cheapest alpha>0 position of every example: the one closest to flipping already
        ex, keep = self.S["ex"], ed.keep
        score = torch.where(keep, self.m0, torch.full_like(self.m0, -torch.inf))
        best = torch.full((self.S["n_ex"],), -torch.inf, dtype=torch.float64)
        best = best.scatter_reduce(0, ex, score, reduce="amax")
        one = keep & (score == best[ex])
        first = torch.zeros(self.S["n_ex"], dtype=torch.bool)
        self.one = torch.zeros_like(one)
        for j in torch.nonzero(one).flatten().tolist():           # break ties
            if not first[ex[j]]:
                first[ex[j]] = True
                self.one[j] = True
        del W0f

    def run(self, tau, mode):
        ed = self.ed
        mask = self.one if mode == "one" else ed.keep
        t = torch.zeros_like(ed.a)
        W = ed.W0
        gain, gains = 1.0, []
        m_prev = dt = None
        for _ in range(K_ROUNDS):
            Wf = W.to(self.device).float()
            E = radius(Wf, "int8") if mode == "int8" else None
            m = margins(Wf, self.S, self.device, E)
            if dt is not None:               # realised margin change per unit of target
                sel = dt > 0
                gain = float((((m - m_prev) * dt)[sel]).sum() / (dt[sel] ** 2).sum())
                gain = min(max(gain, 0.01), 1.0)
                gains.append(gain)
            dt = (tau - m).clamp_min(0) * mask / gain
            m_prev = m
            t = t + dt
            W = ed.write(ed.solve(t))
            del Wf, E
            if self.device == "mps":
                torch.mps.empty_cache()
        tk = t[mask]
        return W, {"t_mean": float(tk.mean()), "t_zero": float((tk == 0).double().mean()),
                   "positions": int(mask.sum()), "gains": gains}


def matched(runs, ref, level, key):
    """Interpolate metric `key` of a sweep at utility == level (None if out of range)."""
    pts = sorted((r["utility"], r[key]) for r in runs)
    u = np.array([p[0] for p in pts])
    v = np.array([p[1] for p in pts])
    if not (u.min() <= level <= u.max()):
        return None
    return float(np.interp(level, u, v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--cache", default=os.path.join(ROOT, "results", "tofu_head_cache.pt"))
    ap.add_argument("--taus", type=float, nargs="*", default=None)
    ap.add_argument("--betas", type=float, nargs="*", default=GROM_BETAS)
    ap.add_argument("--modes", nargs="*", default=["nominal", "int8", "one"])
    ap.add_argument("--out", default="tofu_head_margin.json")
    args = ap.parse_args()
    t0 = time.time()

    cache = torch.load(args.cache)
    ed = HeadEditor(cache, args.device)
    me = MarginEditor(ed, cache, args.device)
    m0 = me.m0[ed.keep]
    print(f"[{time.time()-t0:.0f}s] {int(ed.keep.sum())} alpha>0 positions; initial margin "
          f"median {m0.median():.2f}, {float((m0 < 0).double().mean()):.2f} gold-argmax; "
          f"{int(me.one.sum())} examples for 1/ex", flush=True)

    names = {"nominal": "MT0", "int8": "MT int8", "one": "MT0 1/ex"}
    res = {"original": evaluate(ed.W0, cache, args.device), "runs": []}
    for beta in args.betas:
        W, _ = ed.grom(beta)
        r = {"method": "GROM", "knob": beta, **evaluate(W, cache, args.device)}
        res["runs"].append(r)
        print(f"[{time.time()-t0:.0f}s] GROM     beta={beta:<5g} {fmt(r)}", flush=True)
    for mode in args.modes:
        for tau in (args.taus or TAUS[mode]):
            W, extra = me.run(tau, mode)
            r = {"method": names[mode], "knob": tau, **extra, **evaluate(W, cache, args.device)}
            res["runs"].append(r)
            print(f"[{time.time()-t0:.0f}s] {names[mode]:<8} tau={tau:<5g} {fmt(r)} "
                  f"(mean t {extra['t_mean']:.1f}, zero {extra['t_zero']:.2f})", flush=True)

    # matched-utility table vs GROM
    keys = ["forget_prob", "forget_extr", "cert_int8", "cert_int4", "attack_int4_extr"]
    grom = [r for r in res["runs"] if r["method"] == "GROM"]
    table = {}
    print("\nmatched utility (retain prob): method - GROM")
    for level in (0.858, 0.855, 0.852, 0.849, 0.846, 0.842, 0.838):
        table[level] = {}
        line = f"  U={level:.3f}"
        for meth in ["GROM"] + [names[m] for m in args.modes]:
            runs = [r for r in res["runs"] if r["method"] == meth]
            vals = {k: matched(runs, None, level, k) for k in keys}
            table[level][meth] = vals
            if meth == "GROM":
                line += "  GROM " + " ".join(f"{k.split('_',1)[1]}={v:.3f}" if v is not None else "-"
                                             for k, v in vals.items())
            else:
                g = table[level]["GROM"]
                d = [f"{vals[k]-g[k]:+.3f}" if vals[k] is not None and g[k] is not None else "-"
                     for k in keys]
                line += f" | {meth}: " + " ".join(d)
        print(line)
    res["matched"] = {str(k): v for k, v in table.items()}
    res["total_violations"] = sum(r[f"attack_{q}_violations"] for r in res["runs"] for q in QUANT)
    path = os.path.join(ROOT, "results", args.out)
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print(f"\nviolations {res['total_violations']}; done in {time.time()-t0:.0f}s -> {path}")


if __name__ == "__main__":
    main()
