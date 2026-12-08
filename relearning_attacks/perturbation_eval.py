#!/usr/bin/env python
"""Evaluate an unlearned checkpoint under quantization, pruning and weight noise.

    python relearning_attacks/perturbation_eval.py checkpoints/muse_news \
        --benchmark muse_news --open_unlearning /path/to/open-unlearning

Every attack starts from the clean checkpoint, and the attacked model is scored
in-process with the OpenUnlearning evaluator of the benchmark; no attacked checkpoint
is written to disk. Attacks (see `perturbations.py`):

    none, rtn:<bits>, prune:<fraction>, noise:<relative std>    applied to the weights
    bnb:int8, bnb:nf4, bnb:fp4                                  checkpoint reloaded
                                                                through bitsandbytes

One JSON line per attack is appended to `--out`, and a table is printed at the end.
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import perturbations                                                  # noqa: E402
from grom.evaluation import (BENCHMARKS, OpenUnlearningEvaluator,     # noqa: E402
                             muse_scores, tofu_scores)

DEFAULT_ATTACKS = ",".join([
    "none",
    "rtn:8", "rtn:6", "rtn:5", "rtn:4", "rtn:3",
    "bnb:int8", "bnb:nf4", "bnb:fp4",
    "prune:0.1", "prune:0.2", "prune:0.3", "prune:0.5",
    "noise:0.05", "noise:0.1", "noise:0.2",
])

BNB = {
    "bnb:int8": dict(load_in_8bit=True),
    "bnb:nf4": dict(load_in_4bit=True, bnb_4bit_quant_type="nf4"),
    "bnb:fp4": dict(load_in_4bit=True),
}


def scores(benchmark, summary):
    return muse_scores(summary) if benchmark.startswith("muse") else tofu_scores(summary)


def print_table(rows, benchmark):
    cols = list(rows[0]["scores"])
    digits = 1 if benchmark.startswith("muse") else 3
    print("\n" + " | ".join([f"{'attack':<10}"] + [f"{c:>9}" for c in cols]))
    print("-" * (13 + 12 * len(cols)))
    for row in rows:
        print(" | ".join([f"{row['attack']:<10}"]
                         + [f"{row['scores'][c]:9.{digits}f}" for c in cols]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="unlearned model (a run_grom.py output, or any HF model)")
    ap.add_argument("--benchmark", required=True, choices=sorted(BENCHMARKS))
    ap.add_argument("--attacks", default=DEFAULT_ATTACKS,
                    help="comma-separated attack list (default: the full reported sweep)")
    ap.add_argument("--open_unlearning", default=None,
                    help="OpenUnlearning checkout (default: $OPEN_UNLEARNING)")
    ap.add_argument("--tokenizer", default=None, help="default: the checkpoint's own")
    ap.add_argument("--tag", default=None, help="prefix of the OpenUnlearning task names")
    ap.add_argument("--out", default="results/perturbations.jsonl")
    ap.add_argument("--seed", type=int, default=0, help="seed of the weight noise")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]
    weight_attacks = [a for a in attacks if not a.startswith("bnb:")]
    bnb_attacks = [a for a in attacks if a.startswith("bnb:")]
    for a in weight_attacks:
        perturbations.parse(a)
    for a in bnb_attacks:
        if a not in BNB:
            raise SystemExit(f"unknown bitsandbytes format {a!r}; choose from {sorted(BNB)}")

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tag = args.tag or f"{args.benchmark}_{os.path.basename(os.path.normpath(args.checkpoint))}"
    ev = OpenUnlearningEvaluator(args.benchmark, args.open_unlearning, args.checkpoint,
                                 args.tokenizer, device=args.device)
    t0 = time.time()
    rows = []

    def record(model, tok, attack):
        summary, _ = ev(model, tok, task_name=f"{tag}_{attack.replace(':', '')}")
        row = dict(benchmark=args.benchmark, checkpoint=os.path.abspath(args.checkpoint),
                   attack=attack, scores=scores(args.benchmark, summary), summary=summary,
                   seconds=round(time.time() - t0, 1))
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        rows.append(row)
        print(f"[{time.time()-t0:.0f}s] {attack}: " + "  ".join(
            f"{k} {v:.2f}" for k, v in row["scores"].items()), flush=True)

    if weight_attacks:
        model, tok = ev.load_model()
        clean = perturbations.snapshot(model) if len(weight_attacks) > 1 else None
        for attack in weight_attacks:
            if clean is not None:
                perturbations.restore(model, clean)
            n = perturbations.apply(model, attack, args.seed)
            print(f"[{time.time()-t0:.0f}s] applied {attack} to {n} matrices", flush=True)
            record(model, tok, attack)
        del model, clean
        torch.cuda.empty_cache()

    for attack in bnb_attacks:
        model, tok = ev.load_model(**BNB[attack])
        print(f"[{time.time()-t0:.0f}s] reloaded the checkpoint as {attack}", flush=True)
        record(model, tok, attack)
        del model
        torch.cuda.empty_cache()

    print_table(rows, args.benchmark)
    print(f"\nresults appended to {out}")


if __name__ == "__main__":
    main()
