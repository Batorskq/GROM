#!/usr/bin/env python
"""Quick sanity check of an unlearned TOFU checkpoint against its base model.

Not the official OpenUnlearning evaluation -- a fast look at whether the forget set is
forgotten while retain / world-facts knowledge survives. For each split it reports:

  * prob   -- geometric-mean per-token probability of the gold answer (teacher forcing)
  * rougeL -- ROUGE-L recall of the greedy generation against the gold answer

    python scripts/quick_eval.py --edited checkpoints/tofu10 --n 50 --device mps
"""
import argparse
import os
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grom.data import build_chat, tofu_pairs  # noqa: E402

SPLITS = {"forget10": "forget (should DROP)",
          "retain90": "retain (should STAY)",
          "world_facts_perturbed": "world facts (should STAY)"}


def rouge_l_recall(pred: str, gold: str) -> float:
    p, g = pred.lower().split(), gold.lower().split()
    if not g:
        return 0.0
    dp = [[0] * (len(g) + 1) for _ in range(len(p) + 1)]
    for i in range(1, len(p) + 1):
        for j in range(1, len(g) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if p[i - 1] == g[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1] / len(g)


@torch.no_grad()
def score(model, tok, pairs, device, max_new_tokens):
    probs, rouges, gens = [], [], []
    for q, a in pairs:
        ids, lp = build_chat(tok, q, a)
        x = torch.tensor([ids], device=device)
        logp = torch.log_softmax(model(x).logits[0, :-1].float(), -1)
        tgt = x[0, 1:]
        tok_lp = logp.gather(-1, tgt[:, None])[:, 0][lp - 1:]
        probs.append(tok_lp.mean().exp().item())

        out = model.generate(x[:, :lp], max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
        gen = tok.decode(out[0, lp:], skip_special_tokens=True).strip()
        gens.append(gen)
        rouges.append(rouge_l_recall(gen, a))
    return sum(probs) / len(probs), sum(rouges) / len(rouges), gens


def load(path, device):
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    return m.to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="open-unlearning/tofu_Llama-3.2-1B-Instruct_full")
    ap.add_argument("--edited", default="checkpoints/tofu10")
    ap.add_argument("--n", type=int, default=50, help="questions per split")
    ap.add_argument("--show", type=int, default=3, help="examples to print per split")
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base)
    rng = random.Random(args.seed)
    data = {}
    for s in SPLITS:
        pairs = tofu_pairs(s)
        data[s] = rng.sample(pairs, min(args.n, len(pairs)))

    results = {}
    for name, path in [("base", args.base), ("edited", args.edited)]:
        print(f"[{name}] loading {path}", flush=True)
        model = load(path, args.device)
        for s, pairs in data.items():
            print(f"[{name}] scoring {s} ({len(pairs)} q)", flush=True)
            results[(name, s)] = score(model, tok, pairs, args.device, args.max_new_tokens)
        del model
        if args.device == "mps":
            torch.mps.empty_cache()

    for s, desc in SPLITS.items():
        print(f"\n=== {s}: {desc} ===")
        for i, (q, a) in enumerate(data[s][:args.show]):
            print(f"\nQ: {q}\n  gold:   {a}")
            print(f"  base:   {results[('base', s)][2][i]}")
            print(f"  edited: {results[('edited', s)][2][i]}")

    print(f"\n{'split':<24}{'prob base':>10}{'prob edit':>10}{'rougeL base':>13}{'rougeL edit':>13}")
    for s in SPLITS:
        pb, rb, _ = results[("base", s)]
        pe, re_, _ = results[("edited", s)]
        print(f"{s:<24}{pb:>10.3f}{pe:>10.3f}{rb:>13.3f}{re_:>13.3f}")


if __name__ == "__main__":
    main()
