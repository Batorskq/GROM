#!/usr/bin/env python
"""Exact per-example deletion influence (Theorem 2), for one edited layer.

Because P* is an explicit function of the forget data, the contribution of a single
forget example can be recovered exactly: with A_{-i} = A - (1/s) C_i C_i^T,

    dP_i = P* - P*_{-i} = L_i R_i^T,  R_i = A^{-1} C_i,
    L_i  = (1/s)(D_i - B_{-i} C_i M_i^{-1}),  M_i = I - (1/s) C_i^T A^{-1} C_i.

Every example costs one c_i x c_i solve against a single cached A^{-1}: no n x n
reinversion, no retraining. The script writes the influence of every forget example to
JSON; `plot_influence.py` renders the figure of the paper from that dump.

    python scripts/deletion_influence.py configs/tofu10.yaml --layer 15 \
        --out influence_tofu10.json
"""
import argparse
import json
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grom import EditConfig, load_model                              # noqa: E402
from grom.data import flat_counts, tofu_pairs, token_counts, tokenize_pairs  # noqa: E402
from grom.keys import forward_collect                                # noqa: E402
from grom.targets import specificity_alpha, suppression_D, unit_unembeddings  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--layer", type=int, required=True, help="edited layer to audit")
    ap.add_argument("--out", default="influence.json")
    ap.add_argument("--max_forget_examples", type=int, default=0, help="0 = all")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = EditConfig(**yaml.safe_load(f))
    if args.device:
        cfg.device = args.device
    if cfg.kind != "tofu" or cfg.target != "suppress":
        raise SystemExit("the audit partitions the forget keys by example, which the "
                         "question-answer benchmarks provide")

    t0 = time.time()
    dev = cfg.device
    model, tok = load_model(cfg)
    vocab_size = model.lm_head.weight.shape[0]
    uhat = unit_unembeddings(model)

    forget = tofu_pairs(cfg.forget_split)
    if args.max_forget_examples > 0:
        forget = forget[:args.max_forget_examples]
    retain = []
    for split in cfg.retain_splits:
        retain += tofu_pairs(split)
    fi, fl, fg = tokenize_pairs(tok, forget, True, cfg.template)
    ri, rl, _ = tokenize_pairs(tok, retain, False, cfg.template)
    counts = [len(g) for g in fg]                    # answer tokens per forget example
    alpha = specificity_alpha(flat_counts(fg, vocab_size),
                              token_counts(tok, [a for _, a in retain], vocab_size)).to(dev)
    flat_gold = torch.tensor([g for gs in fg for g in gs]).to(dev)

    # keys: the forget side is collected unsubsampled so columns stay aligned to examples
    down_proj = model.model.layers[args.layer].mlp.down_proj
    Kf, idx = forward_collect(model, tok, fi, fl, dev, module=down_proj, max_cols=None)
    Kr, _ = forward_collect(model, tok, ri, rl, dev, module=down_proj,
                            max_cols=cfg.retain_cols)
    assert idx is None and Kf.shape[1] == sum(counts), (Kf.shape, sum(counts))
    D = suppression_D(uhat, alpha, flat_gold, cfg.strength).double()

    Kf = Kf.double().to(dev)
    Kr = Kr.double().to(dev)
    s, r, n = Kf.shape[1], Kr.shape[1], Kf.shape[0]
    A = cfg.w_r * (Kr @ Kr.T) / r + (Kf @ Kf.T) / s
    mu = cfg.rho * (A.diagonal().sum() / n).item()
    A = A + mu * torch.eye(n, dtype=torch.float64, device=dev)
    Ainv = torch.linalg.inv(A)
    B = (D @ Kf.T) / s
    P = B @ Ainv
    P_norm = P.float().norm().item()
    print(f"[{time.time()-t0:.0f}s] layer {args.layer}: s={s} r={r} n={n} "
          f"examples={len(counts)} ||P*||_F={P_norm:.4f}", flush=True)

    # ---- Woodbury downdate, one example at a time ----------------------------------
    offsets = torch.tensor([0] + counts).cumsum(0)
    influences = []
    for i in range(len(counts)):
        a, b = offsets[i].item(), offsets[i + 1].item()
        if b == a:
            continue
        C = Kf[:, a:b]                                    # n x c_i
        D_i = D[:, a:b].to(dev)                           # d_out x c_i
        AinvC = Ainv @ C
        M = torch.eye(b - a, dtype=torch.float64, device=dev) - (C.T @ AinvC) / s
        BAinvC = B @ AinvC - (D_i @ (C.T @ AinvC)) / s    # = B_{-i} A^{-1} C_i
        L_i = D_i / s - (BAinvC @ torch.linalg.inv(M)) / s
        influences.append((L_i @ AinvC.T).float().norm().item())

    infl = torch.tensor(influences)
    gamma = infl.max().item()
    print(f"[{time.time()-t0:.0f}s] gamma=max_i ||dP_i||_F={gamma:.4f} "
          f"gamma/||P*||={gamma / P_norm:.4f} median={infl.median():.4f}", flush=True)

    # ---- sanity: the most influential example against a brute-force re-solve --------
    i = int(infl.argmax())
    a, b = offsets[i].item(), offsets[i + 1].item()
    keep = torch.ones(s, dtype=torch.bool)
    keep[a:b] = False
    Kf2, D2 = Kf[:, keep], D[:, keep].to(dev)
    A2 = (cfg.w_r * (Kr @ Kr.T) / r + (Kf2 @ Kf2.T) / s
          + mu * torch.eye(n, dtype=torch.float64, device=dev))
    P2 = ((D2 @ Kf2.T) / s) @ torch.linalg.inv(A2)
    print(f"[{time.time()-t0:.0f}s] check example {i}: woodbury={gamma:.6f} "
          f"re-solve={(P - P2).float().norm().item():.6f}", flush=True)

    out = dict(config=os.path.basename(args.config), layer=args.layer, s=s, r=r, n=n,
               beta=cfg.strength, w_r=cfg.w_r, rho=cfg.rho,
               n_forget_examples=len(counts), P_norm=P_norm, gamma=gamma,
               gamma_over_P=gamma / P_norm,
               influences=[float(x) for x in infl],
               influence_cols=[int(c) for c in counts])
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[{time.time()-t0:.0f}s] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
