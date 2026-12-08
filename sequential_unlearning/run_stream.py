#!/usr/bin/env python
"""Sequential unlearning with GROM: deletion requests arrive one at a time.

    # TOFU-10%: 20 requests, one fictitious author (20 QA pairs) each
    python sequential_unlearning/run_stream.py configs/tofu10.yaml --requests 20 \
        --norm_budget 32.06 --out checkpoints/tofu10_stream

    # MUSE-Books: 4 requests, one Harry Potter book each
    python sequential_unlearning/run_stream.py configs/muse_books.yaml --requests 4 \
        --strength 500 --out checkpoints/muse_books_stream

The forget set of a benchmark config is split, in order, into `--requests` contiguous
requests (QA pairs for TOFU, documents for the corpus benchmarks). Each request is
absorbed into GROM's sufficient statistics and discarded; the edit of the union of
all requests so far is then re-solved exactly and applied to the original weights
(see `streaming.py`). After request k the model therefore equals the batch GROM edit
on requests 1..k, and its utility cannot drift with the length of the stream.

Edit strength. A config's strength was tuned for the full forget set. With
`--norm_budget B` the strength of every request is chosen so that the Frobenius norm
of the whole edit equals B -- the norm of the batch edit -- which costs no extra solve
because the edit is linear in the strength. Otherwise `--strength` (default: the
config's) is used at every request.

Outputs, under --out:
    stream.jsonl            one line per request: sizes, strength, edit norm, timings
                            and, with --evaluate, the benchmark scores
    request_XX/             Hugging Face checkpoints, as selected by --save
"""
import argparse
import dataclasses
import json
import os
import sys
import time

import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from grom import EditConfig, load_model, save                         # noqa: E402
from grom.data import (corpus_windows, flat_counts, read_documents,   # noqa: E402
                       text_windows, tofu_pairs, token_counts, tokenize_pairs)
from run_grom import parse_overrides                                  # noqa: E402
from streaming import GROMStream                                      # noqa: E402


def split_evenly(n: int, k: int):
    """[start, end) bounds of k contiguous parts of range(n), sizes differing by <= 1."""
    if not 1 <= k <= n:
        raise SystemExit(f"cannot split {n} forget items into {k} requests")
    bounds, start = [], 0
    for i in range(k):
        end = start + n // k + (1 if i < n % k else 0)
        bounds.append((start, end))
        start = end
    return bounds


def retain_data(cfg: EditConfig, tok, vocab_size: int):
    """(ids, prompt_lens, token_counts) of the retain anchor, as in the batch edit."""
    if cfg.kind == "tofu":
        retain = [pair for split in cfg.retain_splits for pair in tofu_pairs(split)]
        ids, lens, _ = tokenize_pairs(tok, retain, False, cfg.template)
        return ids, lens, token_counts(tok, [a for _, a in retain], vocab_size)
    ids, lens, gold = corpus_windows(tok, cfg.retain_jsonl, cfg.n_docs, cfg.win, cfg.retain_cols)
    return ids, lens, flat_counts(gold, vocab_size)


def request_stream(cfg: EditConfig, tok, k: int):
    """Yield (bounds, n_items, (ids, prompt_lens, gold)) for each request, lazily."""
    if cfg.kind == "tofu":
        items = tofu_pairs(cfg.forget_split)
        for lo, hi in split_evenly(len(items), k):
            yield (lo, hi), hi - lo, tokenize_pairs(tok, items[lo:hi], True, cfg.template)
    else:
        items = read_documents(cfg.forget_jsonl, cfg.n_docs)
        for lo, hi in split_evenly(len(items), k):
            yield (lo, hi), hi - lo, text_windows(tok, items[lo:hi], cfg.win, cfg.forget_cols)


def load_config(path, sets, device):
    with open(path) as f:
        raw = yaml.safe_load(f)
    known = {f.name for f in dataclasses.fields(EditConfig)}
    unknown = set(raw) - known
    if unknown:
        raise SystemExit(f"unknown key(s) in {path}: {sorted(unknown)}")
    raw = parse_overrides(sets, raw)
    if device:
        raw["device"] = device
    return EditConfig(**raw)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="a benchmark config under configs/")
    ap.add_argument("--requests", type=int, required=True,
                    help="number of deletion requests the forget set is split into")
    ap.add_argument("--out", required=True, help="output directory")
    strength = ap.add_mutually_exclusive_group()
    strength.add_argument("--strength", type=float, default=None,
                          help="fixed edit strength at every request (default: the config's)")
    strength.add_argument("--norm_budget", type=float, default=None,
                          help="per-request strength such that ||P||_F equals this value")
    ap.add_argument("--save", choices=["all", "last", "none"], default="last",
                    help="which per-request checkpoints to write (default: the final one)")
    ap.add_argument("--evaluate", action="store_true",
                    help="score the model after each request with OpenUnlearning, in-process")
    ap.add_argument("--eval_at", default=None,
                    help="comma-separated requests to evaluate (default: all)")
    ap.add_argument("--open_unlearning", default=None,
                    help="OpenUnlearning checkout (default: $OPEN_UNLEARNING)")
    ap.add_argument("--stats_device", default=None,
                    help="where the statistics live (default: the model's device); "
                         "'cpu' lets a 7B stream fit a 32 GB GPU")
    ap.add_argument("--device", default=None, help="override the config device")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override individual config fields, as in run_grom.py")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set, args.device)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "stream.jsonl")
    fixed_strength = args.strength if args.strength is not None else cfg.strength
    eval_at = (set(range(1, args.requests + 1)) if args.eval_at is None
               else {int(x) for x in args.eval_at.split(",")})

    evaluator = None
    if args.evaluate:
        from grom.evaluation import OpenUnlearningEvaluator, muse_scores, tofu_scores
        evaluator = OpenUnlearningEvaluator(cfg.name, args.open_unlearning, cfg.base,
                                            cfg.tokenizer, device=cfg.device)

    print(f"=== GROM stream: {cfg.name}, {args.requests} requests ===", flush=True)
    print(f"  base={cfg.base}", flush=True)
    print(f"  layers={cfg.layers} target={cfg.target} w_r={cfg.w_r} rho={cfg.rho} "
          + (f"norm_budget={args.norm_budget}" if args.norm_budget else
             f"strength={fixed_strength}"), flush=True)
    t0 = time.time()
    model, tok = load_model(cfg)
    vocab_size = model.lm_head.weight.shape[0]
    stream = GROMStream(model, cfg.layers, cfg.w_r, cfg.rho, target=cfg.target,
                        seed=cfg.seed, device=cfg.device, stats_device=args.stats_device,
                        batch_size=cfg.batch_size)

    ri, rl, retain_counts = retain_data(cfg, tok, vocab_size)
    stream.add_retain(tok, ri, rl, retain_counts)
    del ri, rl
    print(f"[{time.time()-t0:.0f}s] retain statistics: {stream.r} positions", flush=True)

    rows = []
    for k, ((lo, hi), n_items, (fi, fl, fg)) in enumerate(
            request_stream(cfg, tok, args.requests), start=1):
        ta = time.time()
        n_keys = stream.absorb(tok, fi, fl, fg)
        del fi, fl, fg                     # the raw request is no longer needed
        tb = time.time()
        P = stream.solve()
        unit = stream.norm(P)
        beta = args.norm_budget / unit if args.norm_budget else fixed_strength
        tc = time.time()
        stream.apply(P, beta)

        row = dict(request=k, items=[lo, hi], n_items=n_items, keys=n_keys,
                   forget_positions=stream.s, strength=beta, edit_norm=beta * unit,
                   layer_norms={L: beta * float(p.norm()) for L, p in P.items()},
                   absorb_seconds=round(tb - ta, 2), solve_seconds=round(tc - tb, 2))
        unit_name = "QA pair" if cfg.kind == "tofu" else "document"
        print(f"[{time.time()-t0:.0f}s] request {k}/{args.requests}: {n_items} {unit_name}"
              f"{'s' if n_items != 1 else ''} -> {n_keys} keys | "
              f"absorb {tb-ta:.1f}s, solve {tc-tb:.1f}s | strength {beta:.1f}, "
              f"||P|| {beta*unit:.2f}", flush=True)

        if evaluator is not None and k in eval_at:
            summary, logs = evaluator(model, tok, task_name=f"{cfg.name}_stream_k{k:02d}")
            if cfg.kind == "tofu":
                row["scores"] = tofu_scores(summary, logs, forget_idx=range(0, hi))
            else:
                row["scores"] = muse_scores(summary)
            print("    " + "  ".join(f"{name} {v:.3f}" for name, v in row["scores"].items()
                                     if v is not None), flush=True)

        if args.save == "all" or (args.save == "last" and k == args.requests):
            row["checkpoint"] = os.path.join(out, f"request_{k:02d}")
            save(model, tok, row["checkpoint"])

        stream.reset()                     # keys of the next request: original weights
        rows.append(row)
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        del P
        torch.cuda.empty_cache()

    scored = [r for r in rows if "scores" in r]
    if scored:
        cols = [c for c in scored[0]["scores"] if c != "F_other"]
        digits = 3 if cfg.kind == "tofu" else 1
        print("\n" + " | ".join(["request", "strength"] + [f"{c:>9}" for c in cols]))
        print("-" * (20 + 12 * len(cols)))
        for r in scored:
            print(" | ".join([f"{r['request']:>7}", f"{r['strength']:8.1f}"]
                             + [f"{r['scores'][c]:9.{digits}f}" for c in cols]))
    print(f"\n[{time.time()-t0:.0f}s] stream complete; log in {log_path}", flush=True)


if __name__ == "__main__":
    main()
