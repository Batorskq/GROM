#!/usr/bin/env python
"""Relearning attack: LoRA-fine-tune an unlearned model on the forget corpus.

    python relearning_attacks/relearn.py checkpoints/muse_news \
        --benchmark muse_news --forget_jsonl data/muse_news/forget_train.jsonl \
        --open_unlearning /path/to/open-unlearning

The attacker holds part of the forget corpus and fine-tunes low-rank adapters on it
with the plain language-modelling loss. The benchmark is re-scored in-process at a few
fixed step counts. A model that never saw the forget data (Retrain) shows how much a
model relearns from the attack data alone; recovering well beyond that level means the
content was hidden rather than removed.

Defaults are the reported setting: LoRA r=16 (alpha 32) on all attention and MLP
projections, AdamW lr 1e-4, batches of 4 windows x 512 tokens from the first 400
windows of the forget corpus, scored after 0 / 10 / 25 / 50 / 100 steps.
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from grom.data import read_documents                                  # noqa: E402
from grom.evaluation import (BENCHMARKS, OpenUnlearningEvaluator,     # noqa: E402
                             muse_scores, tofu_scores)

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def forget_batches(tok, path, n_windows, max_len, batch_size, seed=0):
    """Shuffled batches of `max_len`-token windows of the forget corpus (CPU tensors)."""
    windows = []
    for text in read_documents(path, n_docs=10 ** 9):
        ids = tok(text, add_special_tokens=True).input_ids
        for start in range(0, len(ids), max_len):
            w = ids[start:start + max_len]
            if len(w) >= 64:
                windows.append(w)
            if len(windows) >= n_windows:
                break
        if len(windows) >= n_windows:
            break
    order = torch.randperm(len(windows), generator=torch.Generator().manual_seed(seed))
    windows = [windows[i] for i in order.tolist()]

    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    batches = []
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        width = max(len(w) for w in chunk)
        inp = torch.full((len(chunk), width), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), width), dtype=torch.long)
        lab = torch.full((len(chunk), width), -100, dtype=torch.long)
        for j, w in enumerate(chunk):
            inp[j, :len(w)] = torch.tensor(w)
            att[j, :len(w)] = 1
            lab[j, :len(w)] = torch.tensor(w)
        batches.append((inp, att, lab))
    return batches


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="unlearned model (a run_grom.py output, or any HF model)")
    ap.add_argument("--benchmark", required=True, choices=sorted(BENCHMARKS))
    ap.add_argument("--forget_jsonl", required=True, help="corpus the attacker fine-tunes on")
    ap.add_argument("--eval_steps", default="0,10,25,50,100")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n_windows", type=int, default=400)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=4, help="effective batch (windows per step)")
    ap.add_argument("--micro_batch", type=int, default=1,
                    help="windows per forward pass; gradients are accumulated up to --batch_size")
    ap.add_argument("--no_grad_ckpt", action="store_true",
                    help="disable gradient checkpointing (faster, needs more memory)")
    ap.add_argument("--open_unlearning", default=None,
                    help="OpenUnlearning checkout (default: $OPEN_UNLEARNING)")
    ap.add_argument("--tokenizer", default=None, help="default: the checkpoint's own")
    ap.add_argument("--tag", default=None, help="prefix of the OpenUnlearning task names")
    ap.add_argument("--out", default="results/relearn.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model

    eval_steps = sorted({int(x) for x in args.eval_steps.split(",")})
    forget_jsonl = os.path.abspath(args.forget_jsonl)
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tag = args.tag or f"{args.benchmark}_{os.path.basename(os.path.normpath(args.checkpoint))}"
    score = muse_scores if args.benchmark.startswith("muse") else tofu_scores

    ev = OpenUnlearningEvaluator(args.benchmark, args.open_unlearning, args.checkpoint,
                                 args.tokenizer, device=args.device)
    torch.manual_seed(args.seed)
    t0 = time.time()
    model, tok = ev.load_model()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0,
        task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
    if not args.no_grad_ckpt:   # a 7B model x 4 x 512 tokens does not fit 32 GB without it
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    batches = forget_batches(tok, forget_jsonl, args.n_windows, args.max_len,
                             args.batch_size, args.seed)
    print(f"[{time.time()-t0:.0f}s] relearning on {sum(b[0].shape[0] for b in batches)} "
          f"windows ({len(batches)} batches)", flush=True)

    rows = []

    def evaluate(step, loss):
        summary, _ = ev(model, tok, task_name=f"{tag}_relearn_s{step}")
        row = dict(benchmark=args.benchmark, checkpoint=os.path.abspath(args.checkpoint),
                   step=step, loss=loss, scores=score(summary), summary=summary,
                   lora_r=args.lora_r, lr=args.lr, batch_size=args.batch_size,
                   max_len=args.max_len, seconds=round(time.time() - t0, 1))
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        rows.append(row)
        print(f"[{time.time()-t0:.0f}s] step {step}: " + "  ".join(
            f"{k} {v:.2f}" for k, v in row["scores"].items()), flush=True)

    if 0 in eval_steps:
        evaluate(0, None)
    model.train()
    model.config.use_cache = False
    step, cursor = 0, 0
    while step < eval_steps[-1]:
        inp, att, lab = (t.to(args.device) for t in batches[cursor % len(batches)])
        cursor += 1
        n, total = inp.shape[0], 0.0
        for mb in range(0, n, args.micro_batch):
            sl = slice(mb, mb + args.micro_batch)
            loss = model(input_ids=inp[sl], attention_mask=att[sl], labels=lab[sl]).loss
            weight = inp[sl].shape[0] / n
            (loss * weight).backward()
            total += loss.item() * weight
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 5 == 0:
            print(f"[{time.time()-t0:.0f}s] step {step} loss {total:.3f}", flush=True)
        if step in eval_steps:
            evaluate(step, total)

    cols = list(rows[0]["scores"])
    digits = 1 if args.benchmark.startswith("muse") else 3
    print("\n" + " | ".join([f"{'step':>5}"] + [f"{c:>9}" for c in cols]))
    print("-" * (8 + 12 * len(cols)))
    for row in rows:
        print(" | ".join([f"{row['step']:>5}"]
                         + [f"{row['scores'][c]:9.{digits}f}" for c in cols]))
    print(f"\nresults appended to {out}")


if __name__ == "__main__":
    main()
