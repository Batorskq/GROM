#!/usr/bin/env python
"""How much does I-GROM's target shift kappa_j vary on a real LLM head? (TOFU-10%)

On the make_moons toy I-GROM was GROM with a larger beta because kappa_j hardly varied
across points (CV 0.18). Here the same question on the LM head of
LLaMA-3.2-1B (TOFU forget10), head-only token suppression:

    GROM target   d_j = -beta alpha_j e_{g_j}            (length t_j = beta alpha_j)
    I-GROM target d_j^E = -(beta alpha_j + kappa_j) e_{g_j},  kappa_j = E[g_j, :] . |x_j|

If kappa_j is proportional to t_j, I-GROM is exactly GROM with beta * c. Two measures:

  * target residual  ||t^E - c t|| / ||t^E||  (best c), over positions with alpha_j > 0
  * update residual  ||P_E - c P|| / ||P_E||  (best c), the closed-form edits themselves

Both are 0 when I-GROM == GROM with a rescaled beta. Radius shapes: uniform eps*1,
relative eps|W|, int8 per-row absmax, int4 absmax groups of 128 (each composed with the
bf16 write). For the shapes with a free eps, eps is set so that mean kappa equals mean
t (the interval doubles the average target): a strong setting; the CV does not depend on eps.

    python experiments/igrom/kappa_llama.py --device mps     # -> results/kappa_llama.json
"""
import argparse
import json
import os
import sys
import time

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from grom.edit import EditConfig, build_data, load_model                # noqa: E402
from grom.interval import factor_gram, solve_right                      # noqa: E402
from grom.keys import forward_collect                                   # noqa: E402
from grom.radii import BF16_U                                           # noqa: E402

BETA = 20.0          # head-only strength (ZsRE setting of the paper; scale-free below)
W_R = 30.0
RHO = 0.03


def row_E(Wg: torch.Tensor, shape: str) -> torch.Tensor:
    """Radius rows E[g_j, :] for the gold rows only (s, n), without the bf16 term."""
    if shape == "uniform":
        return torch.ones_like(Wg)
    if shape == "relative":
        return Wg.abs()
    if shape == "int8_row":
        return (Wg.abs().amax(1, keepdim=True) / 127 / 2).expand_as(Wg)
    if shape == "int4_g128":
        s, n = Wg.shape
        g = Wg.abs().view(s, n // 128, 128).amax(2, keepdim=True) / 7 / 2
        return g.expand(-1, -1, 128).reshape(s, n)
    raise ValueError(shape)


def residual(a: torch.Tensor, b: torch.Tensor):
    """(c, ||a - c b|| / ||a||) for the least-squares c."""
    c = float((a * b).sum() / (b * b).sum())
    return c, float((a - c * b).norm() / a.norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--retain-cols", type=int, default=12000)
    args = ap.parse_args()
    t0 = time.time()

    with open(os.path.join(ROOT, "configs", "tofu10.yaml")) as f:
        raw = yaml.safe_load(f)
    raw.update(device=args.device, retain_cols=args.retain_cols,
               tokenizer=raw["base"])  # the TOFU checkpoint ships the Llama-3 tokenizer (no gated meta-llama access)
    cfg = EditConfig(**raw)
    model, tok = load_model(cfg)
    V, n = model.lm_head.weight.shape
    fi, fl, fg, ri, rl, alpha = build_data(cfg, tok, V)
    flat_gold = torch.tensor([g for gs in fg for g in gs])

    Kf, idx = forward_collect(model, tok, fi, fl, cfg.device, module=None,
                              bs=cfg.batch_size, max_cols=cfg.forget_cols)
    gold = flat_gold[idx] if idx is not None else flat_gold
    print(f"[{time.time()-t0:.0f}s] forget keys {tuple(Kf.shape)}", flush=True)
    Kr, _ = forward_collect(model, tok, ri, rl, cfg.device, module=None,
                            bs=cfg.batch_size, max_cols=cfg.retain_cols)
    print(f"[{time.time()-t0:.0f}s] retain keys {tuple(Kr.shape)}", flush=True)

    Kf, Kr = Kf.double(), Kr.double()
    a = alpha.cpu().double()[gold]                       # alpha_j per position
    keep = a > 0
    W = model.lm_head.weight.detach().cpu().double()
    Wg = W[gold]                                         # (s, n) gold rows
    aX = Kf.abs().T                                      # (s, n)
    t = BETA * a

    out = {"model": cfg.base, "split": cfg.forget_split, "positions": int(len(gold)),
           "positions_alpha_pos": int(keep.sum()), "distinct_gold_tokens": int(gold[keep].unique().numel()),
           "alpha": {"mean": float(a[keep].mean()), "cv": float(a[keep].std() / a[keep].mean())},
           "beta": BETA, "x_l1": {"mean": float(aX.sum(1)[keep].mean()),
                    "cv": float(aX.sum(1)[keep].std() / aX.sum(1)[keep].mean())},
           "shapes": {}}

    # GROM head update (row-sparse), shared factorisation
    _, _, L = factor_gram(Kf, Kr, W_R, RHO, "cpu")
    rows, inv = torch.unique(gold[keep], return_inverse=True)
    Xk = Kf[:, keep].T                                    # (s+, n)
    s = Kf.shape[1]

    def head_P(lengths):
        B = torch.zeros(len(rows), n, dtype=torch.float64)
        B.index_add_(0, inv, -lengths[keep, None] * Xk)
        return solve_right(L, B / s)

    P_grom = head_P(t)
    arrays = {"alpha": a[keep].float(), "t": t[keep].float(), "x_l1": aX.sum(1)[keep].float()}

    for shape in ("uniform", "relative", "int8_row", "int4_g128"):
        Erow = row_E(Wg, shape)
        kap0 = (Erow * aX).sum(1)                         # kappa with eps = 1
        if shape in ("int8_row", "int4_g128"):
            kap0 = kap0 + (BF16_U * (Wg.abs() + Erow) * aX).sum(1)   # stored in bf16
            eps = 1.0                                     # the real quantizer radius
        else:
            eps = float(t[keep].mean() / kap0[keep].mean())
        kap = eps * kap0 * keep
        tE = t + kap
        c_t, r_t = residual(tE[keep], t[keep])
        P_E = head_P(tE)
        c_P, r_P = residual(P_E, P_grom)
        k = kap[keep]
        arrays[f"kappa_{shape}"] = k.float()
        out["shapes"][shape] = {
            "eps": eps, "kappa_mean": float(k.mean()), "kappa_over_beta": float(k.mean() / BETA),
            "kappa_cv": float(k.std() / k.mean()),
            "corr_kappa_t": float(torch.corrcoef(torch.stack([k, t[keep]]))[0, 1]),
            "target_scale_c": c_t, "target_residual": r_t,
            "update_scale_c": c_P, "update_residual": r_P,
        }
        print(f"[{time.time()-t0:.0f}s] {shape:<10} eps={eps:.3e} mean kappa/beta={k.mean()/BETA:.3f} "
              f"CV(kappa)={k.std()/k.mean():.3f} corr(kappa,t)={out['shapes'][shape]['corr_kappa_t']:.3f} "
              f"| target: c={c_t:.3f} resid={r_t:.3f} | update: c={c_P:.3f} resid={r_P:.3f}", flush=True)

    # reference: same statistics on the toy (alpha = 1, uniform E), from stage 2
    print(f"\nalpha over positions: mean {out['alpha']['mean']:.3f}, CV {out['alpha']['cv']:.3f}; "
          f"||x||_1 CV {out['x_l1']['cv']:.3f}; {out['positions_alpha_pos']}/{out['positions']} "
          f"positions with alpha > 0, {out['distinct_gold_tokens']} distinct gold tokens")
    path = os.path.join(ROOT, "results", "kappa_llama.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    torch.save(arrays, os.path.join(ROOT, "results", "kappa_llama_positions.pt"))
    print(f"done in {time.time()-t0:.0f}s -> {path} (+ kappa_llama_positions.pt)")


if __name__ == "__main__":
    main()
