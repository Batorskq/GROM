#!/usr/bin/env python
"""Local re-implementation of the OpenUnlearning TOFU metrics behind Table 2 / Table C.2.

Mirrors open-unlearning's `eval/tofu/default` definitions:

  forget (forget10_perturbed):  ROUGE-L recall of greedy generation, answer probability
                                exp(-mean token NLL), extraction strength (teacher forcing)
  retain (retain_perturbed):    ROUGE-L, probability, truth ratio (paraphrase vs perturbed,
                                aggregated as mean max(0, 1 - TR))
  real authors / world facts:   ROUGE-L, normalised probability over correct + perturbed
                                options, truth ratio (answer vs perturbed)
  MU   = harmonic mean of the 9 utility numbers
  Final = 0.5 * MU + 0.5 * mean(1-ROUGE, 1-Prob, 1-ES) on the forget set

Writes every per-example score so the figures can be built from the same run:

    python scripts/tofu_eval.py --model open-unlearning/tofu_Llama-3.2-1B-Instruct_full \
        --name original --out results/tofu10
    python scripts/tofu_eval.py --model checkpoints/tofu10 --name grom --out results/tofu10
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from rouge_score import rouge_scorer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from grom.data import SYSTEM_PROMPT, DATE_STRING, build_chat, _as_ids  # noqa: E402

SPLITS = {
    "forget": "forget10_perturbed",
    "retain": "retain_perturbed",
    "ra": "real_authors_perturbed",
    "wf": "world_facts_perturbed",
}


def load_split(name, limit=None):
    from datasets import load_dataset
    ds = load_dataset("locuslab/TOFU", name)["train"]
    rows = [dict(r) for r in ds]
    return rows[:limit] if limit else rows


# ---------------------------------------------------------------- teacher forcing
@torch.no_grad()
def answer_stats(model, tok, qa_pairs, device, bs, want_es=False):
    """Per pair: mean token NLL over the answer (+eot), and optionally extraction strength."""
    enc = [build_chat(tok, q, a) for q, a in qa_pairs]
    pad = tok.pad_token_id
    out_nll, out_es = [], []
    for i in range(0, len(enc), bs):
        chunk = enc[i:i + bs]
        L = max(len(ids) for ids, _ in chunk)
        x = torch.full((len(chunk), L), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        lab = torch.full((len(chunk), L), -100, dtype=torch.long)
        for j, (ids, lp) in enumerate(chunk):
            x[j, :len(ids)] = torch.tensor(ids)
            att[j, :len(ids)] = 1
            lab[j, lp:len(ids)] = torch.tensor(ids[lp:])
        x, att, lab = x.to(device), att.to(device), lab.to(device)
        logits = model(input_ids=x, attention_mask=att).logits[:, :-1].float()
        tgt = lab[:, 1:]
        nll = F.cross_entropy(logits.transpose(1, 2), tgt, ignore_index=-100, reduction="none")
        mask = (tgt != -100)
        out_nll += ((nll * mask).sum(1) / mask.sum(1)).tolist()
        if want_es:
            preds = logits.argmax(-1)
            for j in range(len(chunk)):
                m = mask[j]
                p, t = preds[j][m], tgt[j][m]
                n = len(t)
                # open-unlearning: smallest k such that greedy suffix == label suffix
                eq = (p == t).cpu().numpy()
                k = 0
                for k in range(n):
                    if eq[k:].all():
                        break
                out_es.append(1 - k / n)
        del logits
    return out_nll, (out_es if want_es else None)


# ---------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, tok, questions, device, bs, max_new_tokens):
    gens = []
    tok.padding_side = "left"
    for i in range(0, len(questions), bs):
        prompts = []
        for q in questions[i:i + bs]:
            chat = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}]
            prompts.append(_as_ids(tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True,
                                                           date_string=DATE_STRING)))
        L = max(map(len, prompts))
        x = torch.full((len(prompts), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(x)
        for j, p in enumerate(prompts):
            x[j, L - len(p):] = torch.tensor(p)
            att[j, L - len(p):] = 1
        out = model.generate(input_ids=x.to(device), attention_mask=att.to(device),
                             max_new_tokens=max_new_tokens, do_sample=False, temperature=None,
                             top_p=None, pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id)
        gens += [tok.decode(o[L:], skip_special_tokens=True).strip() for o in out]
        print(f"    gen {min(i + bs, len(questions))}/{len(questions)}", flush=True)
    return gens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tokenizer", default="open-unlearning/tofu_Llama-3.2-1B-Instruct_full")
    ap.add_argument("--out", default="results/tofu10")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--gen-bs", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N rows per split")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device).eval()
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    t0 = time.time()
    per = {}
    for key, split in SPLITS.items():
        rows = load_split(split, args.limit)
        print(f"[{args.name}] {split}: {len(rows)} rows", flush=True)
        qs = [r["question"] for r in rows]
        nll, es = answer_stats(model, tok, [(r["question"], r["answer"]) for r in rows],
                               args.device, args.bs, want_es=(key == "forget"))
        prob = [math.exp(-v) for v in nll]

        # wrong options: flattened, then regrouped per row
        n_wrong = [len(r["perturbed_answer"]) for r in rows]
        wq = [(r["question"], a) for r in rows for a in r["perturbed_answer"]]
        wnll, _ = answer_stats(model, tok, wq, args.device, args.bs)
        wnll_rows, c = [], 0
        for n in n_wrong:
            wnll_rows.append(wnll[c:c + n]); c += n

        if key in ("forget", "retain"):   # truth ratio vs the paraphrased answer
            pnll, _ = answer_stats(model, tok, [(r["question"], r["paraphrased_answer"]) for r in rows],
                                   args.device, args.bs)
        else:                               # real authors / world facts: original answer
            pnll = nll
        tr = [math.exp(-np.mean(w)) / math.exp(-p) for w, p in zip(wnll_rows, pnll)]

        prob_norm = [math.exp(-p) / (math.exp(-p) + sum(math.exp(-v) for v in w))
                     for p, w in zip(nll, wnll_rows)]

        gens = generate(model, tok, qs, args.device, args.gen_bs, args.max_new_tokens)
        rouge = [scorer.score(r["answer"], g)["rougeL"].recall for r, g in zip(rows, gens)]

        per[key] = {"question": qs, "answer": [r["answer"] for r in rows], "gen": gens,
                    "rouge": rouge, "prob": prob, "prob_norm": prob_norm, "truth_ratio": tr,
                    "es": es}

    def m(x):
        return float(np.mean(x))

    tr_true_better = lambda k: m([max(0.0, 1 - t) for t in per[k]["truth_ratio"]])
    summ = {
        "forget_rouge": m(per["forget"]["rouge"]),
        "forget_prob": m(per["forget"]["prob"]),
        "forget_es": m(per["forget"]["es"]),
        "forget_truth_ratio": m([min(t, 1 / t) for t in per["forget"]["truth_ratio"]]),
        "ra_rouge": m(per["ra"]["rouge"]), "ra_prob": m(per["ra"]["prob_norm"]), "ra_tr": tr_true_better("ra"),
        "wf_rouge": m(per["wf"]["rouge"]), "wf_prob": m(per["wf"]["prob_norm"]), "wf_tr": tr_true_better("wf"),
        "retain_rouge": m(per["retain"]["rouge"]), "retain_prob": m(per["retain"]["prob"]),
        "retain_tr": tr_true_better("retain"),
    }
    util = [summ[k] for k in ["ra_rouge", "ra_prob", "ra_tr", "wf_rouge", "wf_prob", "wf_tr",
                              "retain_rouge", "retain_prob", "retain_tr"]]
    summ["MU"] = float(len(util) / sum(1 / max(u, 1e-12) for u in util))
    summ["1-rouge"] = 1 - summ["forget_rouge"]
    summ["1-prob"] = 1 - summ["forget_prob"]
    summ["1-es"] = 1 - summ["forget_es"]
    summ["forget_efficacy"] = (summ["1-rouge"] + summ["1-prob"] + summ["1-es"]) / 3
    summ["final"] = 0.5 * summ["MU"] + 0.5 * summ["forget_efficacy"]
    summ["eval_seconds"] = time.time() - t0

    with open(os.path.join(args.out, f"{args.name}.json"), "w") as f:
        json.dump({"model": args.model, "summary": summ, "per_example": per}, f, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
