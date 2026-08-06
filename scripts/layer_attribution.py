#!/usr/bin/env python
"""Logit-lens layer attribution: which layers write the memorised forget tokens.

This is how the edited band in each config was chosen (Stage 3 of the method). For
each MLP layer L we read its `down_proj` output o_L at forget/retain positions and
score its direct contribution to the gold-token logit through the LM head:

    F_L = sum_j alpha_j <W_U[g_j], o_L,j> / sum_j alpha_j     (forget)
    R_L = mean_i <W_U[h_i], o_L,i>                            (retain)
    S_L = F_L - R_L

The script then reports the contiguous band of width k with the largest mean score,
which is the band already recorded in the config.

    python scripts/layer_attribution.py configs/tofu10.yaml --k 5

Attribution is defined for the token-suppression benchmarks. WMDP is scored by
multiple-choice accuracy rather than generated text, so it follows the established
convention of a single mid layer instead.
"""
import argparse
import os
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grom import EditConfig, load_model                              # noqa: E402
from grom.data import (corpus_windows, flat_counts, tofu_pairs,      # noqa: E402
                       token_counts, tokenize_pairs)
from grom.targets import specificity_alpha                           # noqa: E402


@torch.no_grad()
def direct_logit_effect(model, tok, ids_list, lp_list, gold_list, WU, n_layers, device,
                        alpha=None, bs=8):
    """Mean (optionally alpha-weighted) direct logit contribution of every layer."""
    effect = torch.zeros(n_layers, dtype=torch.float64, device=device)
    total = 0.0
    cap, hooks = {}, []
    for L in range(n_layers):
        dp = model.model.layers[L].mlp.down_proj
        hooks.append(dp.register_forward_hook(
            lambda m, i, o, L=L: cap.__setitem__(L, o.detach())))

    pad = tok.pad_token_id
    for b in range(0, len(ids_list), bs):
        chunk, lps, golds = ids_list[b:b + bs], lp_list[b:b + bs], gold_list[b:b + bs]
        width = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), width), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), width), dtype=torch.long)
        for j, ids in enumerate(chunk):
            inp[j, :len(ids)] = torch.tensor(ids)
            att[j, :len(ids)] = 1
        model.model(input_ids=inp.to(device), attention_mask=att.to(device))
        for j, ids in enumerate(chunk):
            pos = list(range(lps[j] - 1, len(ids) - 1)) or [len(ids) - 1]
            g = torch.tensor(golds[j], device=device)
            wu = WU[g].double()
            w = (alpha[g].double() if alpha is not None
                 else torch.ones(len(pos), device=device, dtype=torch.float64))
            for L in range(n_layers):
                o = cap[L][j, pos, :].double()
                effect[L] += ((o * wu).sum(1) * w).sum()
            total += float(w.sum())

    for h in hooks:
        h.remove()
    return (effect / total).cpu()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--k", type=int, default=0,
                    help="band width to report (default: the config's own width)")
    ap.add_argument("--retain_n", type=int, default=600,
                    help="retain examples/windows scored (attribution only)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = EditConfig(**yaml.safe_load(f))
    if args.device:
        cfg.device = args.device
    if cfg.target != "suppress":
        raise SystemExit("logit-lens attribution applies to the token-suppression "
                         "benchmarks; see the docstring for WMDP.")

    t0 = time.time()
    model, tok = load_model(cfg)
    WU = model.lm_head.weight.detach()
    vocab_size = WU.shape[0]
    n_layers = len(model.model.layers)
    print(f"[{time.time()-t0:.0f}s] loaded {cfg.base}: {n_layers} layers", flush=True)

    if cfg.kind == "tofu":
        forget = tofu_pairs(cfg.forget_split)
        retain = tofu_pairs(cfg.retain_splits[0])[:args.retain_n]
        fi, fl, fg = tokenize_pairs(tok, forget, True, cfg.template)
        ri, rl, rg = tokenize_pairs(tok, retain, True, cfg.template)
        retain_counts = token_counts(tok, [a for _, a in retain], vocab_size)
    else:
        fi, fl, fg = corpus_windows(tok, cfg.forget_jsonl, cfg.n_docs, cfg.win, cfg.forget_cols)
        ri, rl, rg = corpus_windows(tok, cfg.retain_jsonl, cfg.n_docs, cfg.win, cfg.retain_cols)
        retain_counts = flat_counts(rg, vocab_size)
    alpha = specificity_alpha(flat_counts(fg, vocab_size), retain_counts).to(cfg.device)

    F = direct_logit_effect(model, tok, fi, fl, fg, WU, n_layers, cfg.device, alpha=alpha)
    R = direct_logit_effect(model, tok, ri, rl, rg, WU, n_layers, cfg.device, alpha=None)
    S = F - R

    print(f"\n{'layer':>5} {'F_L':>10} {'R_L':>10} {'S_L':>10}")
    for L in range(n_layers):
        print(f"{L:>5} {F[L]:>10.3f} {R[L]:>10.3f} {S[L]:>10.3f}")

    k = args.k or len(cfg.layers)
    best_a = max(range(n_layers - k + 1), key=lambda a: S[a:a + k].mean())
    print(f"\nbest contiguous band of width {k}: layers "
          f"{list(range(best_a, best_a + k))} (mean score {S[best_a:best_a+k].mean():.3f})")
    print(f"band recorded in {os.path.basename(args.config)}: {cfg.layers}")


if __name__ == "__main__":
    main()
