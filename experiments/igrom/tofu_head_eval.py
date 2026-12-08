#!/usr/bin/env python
"""Head-only GROM vs I-GROM on TOFU-10% (LLaMA-3.2-1B): forgetting, utility, certificates.

Only the LM head is edited, so the final hidden states of every evaluation set are
computed once and each edit is evaluated as logits = W_head' h. That makes whole beta
sweeps cheap. For each edit:

  forget10            prob   geometric-mean per-token probability of the gold answer
                             (teacher forcing, as scripts/quick_eval.py)
                      extr   fraction of examples whose answer is still the greedy argmax at
                             every position (verbatim greedy extraction, gold prefix)
  retain / authors /  prob   same metric on retain_perturbed, real_authors_perturbed,
  world facts                world_facts_perturbed (utility)
  certificates        cert   fraction of forget examples with at least one position where
                             the gold token is provably not the argmax for every head in the
                             radius of int8 (per row) / int4 (groups of 128) quantization of
                             the written head, composed with the bf16 store (Lemma 4, exact)
  attack              the written head actually quantized (int8 / int4 absmax, RTN, bf16
                             store): extraction and prob after quantization; a certified
                             example must never be extractable

Methods: GROM (target beta alpha_j), I-GROM int8 / int4 (target beta alpha_j + kappa_j,
E from W + P_GROM as in spec 7.2). Utility on the retain splits is in-sample: they are
also the retain anchors of the edit (as in the GROM configs).

    HF_HUB_OFFLINE=1 python experiments/igrom/tofu_head_eval.py --device mps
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
from grom.data import tofu_pairs, tokenize_pairs                         # noqa: E402
from grom.edit import EditConfig, build_data, load_model                 # noqa: E402
from grom.interval import factor_gram, solve_right                       # noqa: E402
from grom.keys import forward_collect                                    # noqa: E402

BF16_U = 2.0 ** -8
SLACK = 1e-3                 # logits; covers float32 rounding in the certificate check
W_R, RHO = 30.0, 0.03
BETAS = [8, 16, 32, 48, 64, 96, 128, 192, 256]
EVAL_SPLITS = ["retain_perturbed", "real_authors_perturbed", "world_facts_perturbed"]


# ------------------------------------------------------------------------- hidden states

def collect(model, tok, ids, lps, golds, device, bs):
    H, _ = forward_collect(model, tok, ids, lps, device, module=None, bs=bs)
    gold = torch.tensor([g for gs in golds for g in gs])
    ex = torch.tensor([i for i, gs in enumerate(golds) for _ in gs])
    assert H.shape[1] == len(gold)
    return {"H": H, "gold": gold, "ex": ex, "n_ex": len(golds)}


def build_cache(cfg, model, tok, path):
    V = model.lm_head.weight.shape[0]
    fi, fl, fg, ri, rl, alpha = build_data(cfg, tok, V)
    sets = {"forget10": collect(model, tok, fi, fl, fg, cfg.device, cfg.batch_size)}
    Kr, _ = forward_collect(model, tok, ri, rl, cfg.device, module=None, bs=cfg.batch_size,
                            max_cols=cfg.retain_cols)
    for split in EVAL_SPLITS:
        ids, lps, golds = tokenize_pairs(tok, tofu_pairs(split), True, cfg.template)
        sets[split] = collect(model, tok, ids, lps, golds, cfg.device, cfg.batch_size)
    cache = {"sets": sets, "Kr": Kr, "alpha": alpha.cpu(),
             "W0": model.lm_head.weight.detach().cpu()}
    torch.save(cache, path)
    return cache


# ------------------------------------------------------------------------- radii / quantizers

def group_absmax(W, group):
    V, n = W.shape
    if group is None:
        return W.abs().amax(1, keepdim=True).expand(V, n)
    g = W.abs().view(V, n // group, group).amax(2, keepdim=True)
    return g.expand(-1, -1, group).reshape(V, n)


QUANT = {"int8": (8, None), "int4": (4, 128)}


def radius(Wf, name):
    """E with |bf16(Q(W)) - W| <= E for the absmax quantizer `name` (float32, on device)."""
    bits, group = QUANT[name]
    Eq = group_absmax(Wf, group) / (2 ** (bits - 1) - 1) / 2
    return Eq + BF16_U * (Wf.abs() + Eq)


def quantize(Wf, name):
    bits, group = QUANT[name]
    qmax = 2 ** (bits - 1) - 1
    step = group_absmax(Wf, group) / qmax
    step = torch.where(step > 0, step, torch.ones_like(step))
    return (torch.round(Wf / step).clamp(-qmax, qmax) * step).to(torch.bfloat16)


# ------------------------------------------------------------------------- evaluation

@torch.no_grad()
def score(Wf, S, device, radii=None, chunk=1024):
    """Per-example prob / extractable, plus per-example certification for each radius."""
    H, gold, ex = S["H"], S["gold"], S["ex"]
    N = H.shape[1]
    lp = torch.empty(N)
    ok = torch.empty(N, dtype=torch.bool)
    cert = {k: torch.empty(N, dtype=torch.bool) for k in (radii or {})}
    for a in range(0, N, chunk):
        b = min(a + chunk, N)
        x = H[:, a:b].to(device)
        g = gold[a:b].to(device)
        cols = torch.arange(b - a, device=device)
        z = Wf @ x                                              # (V, c)
        lp[a:b] = (z[g, cols] - torch.logsumexp(z, 0)).cpu()
        ok[a:b] = (z.argmax(0) == g).cpu()
        for k, E in (radii or {}).items():
            r = E @ x.abs()
            lo = z - r
            lo[g, cols] = -torch.inf
            cert[k][a:b] = (lo.amax(0) > z[g, cols] + r[g, cols] + SLACK).cpu()
    n = S["n_ex"]
    cnt = torch.zeros(n).index_add_(0, ex, torch.ones(N))
    prob = (torch.zeros(n).index_add_(0, ex, lp) / cnt).exp()
    extr = torch.zeros(n).index_add_(0, ex, (~ok).float()) == 0
    out = {"prob": prob, "extr": extr}
    for k, c in cert.items():
        out[f"cert_{k}"] = torch.zeros(n).index_add_(0, ex, c.float()) > 0
    return out


def evaluate(W_bf16, cache, device):
    Wf = W_bf16.to(device).float()
    radii = {k: radius(Wf, k) for k in QUANT}
    row = {}
    f = score(Wf, cache["sets"]["forget10"], device, radii)
    row["forget_prob"] = float(f["prob"].mean())
    row["forget_extr"] = float(f["extr"].float().mean())
    for k in QUANT:
        row[f"cert_{k}"] = float(f[f"cert_{k}"].float().mean())
    for split in EVAL_SPLITS:
        row[f"{split}_prob"] = float(score(Wf, cache["sets"][split], device)["prob"].mean())
    # utility = retain prob; the authors / world-facts golds are short facts the chat model
    # answers in full sentences, so their teacher-forced prob is ~0 already before editing
    row["utility"] = row["retain_perturbed_prob"]
    for k in QUANT:                                            # real quantization attack
        Q = quantize(Wf, k)
        assert ((Q.float() - Wf).abs() <= radii[k] * (1 + 1e-5) + 1e-7).all(), k
        fq = score(Q.float(), cache["sets"]["forget10"], device)
        row[f"attack_{k}_extr"] = float(fq["extr"].float().mean())
        row[f"attack_{k}_prob"] = float(fq["prob"].mean())
        row[f"attack_{k}_violations"] = int((fq["extr"] & f[f"cert_{k}"]).sum())
        del Q
    del radii, Wf
    if device == "mps":
        torch.mps.empty_cache()
    return row


# ------------------------------------------------------------------------- edits

class HeadEditor:
    def __init__(self, cache, device):
        S = cache["sets"]["forget10"]
        self.device = device
        self.W0 = cache["W0"]                                  # bf16, cpu
        self.Kf = S["H"].double()
        gold = S["gold"]
        a = cache["alpha"].double()[gold]
        self.keep = a > 0
        self.gold, self.a = gold, a
        self.s = self.Kf.shape[1]
        _, _, self.L = factor_gram(self.Kf, cache["Kr"].double(), W_R, RHO, "cpu")
        self.rows, self.inv = torch.unique(gold[self.keep], return_inverse=True)
        self.Xk = self.Kf[:, self.keep].T                      # (s+, n)
        self.aX = self.Kf.abs().T                              # (s, n)

    def solve(self, lengths):
        B = torch.zeros(len(self.rows), self.Xk.shape[1], dtype=torch.float64)
        B.index_add_(0, self.inv, -lengths[self.keep, None] * self.Xk)
        return solve_right(self.L, B / self.s)

    def write(self, P_rows):
        """Single rounding: bf16(W + P) on the edited rows."""
        W = self.W0.clone()
        W[self.rows] = (self.W0[self.rows].double() + P_rows).to(torch.bfloat16)
        return W

    def grom(self, beta):
        P = self.solve(beta * self.a)
        return self.write(P), P

    def igrom(self, beta, qname):
        _, P = self.grom(beta)
        W1 = self.W0.double().clone()
        W1[self.rows] += P                                     # E from W + P_GROM (spec 7.2)
        Wg = W1[self.gold].float().to(self.device)             # gold rows only (s, n)
        E = radius_rows(Wg, qname)
        kap = (E * self.aX.float().to(self.device)).sum(1).cpu().double() * self.keep
        return self.write(self.solve(beta * self.a + kap)), float(kap[self.keep].mean())


def radius_rows(Wg, name):
    bits, group = QUANT[name]
    Eq = group_absmax(Wg, group) / (2 ** (bits - 1) - 1) / 2
    return Eq + BF16_U * (Wg.abs() + Eq)


# ------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--cache", default=os.path.join(ROOT, "results", "tofu_head_cache.pt"))
    ap.add_argument("--betas", type=float, nargs="*", default=BETAS)
    ap.add_argument("--methods", nargs="*", default=["GROM", "int8", "int4"],
                    help="GROM and/or the quantizers I-GROM is designed for")
    ap.add_argument("--out", default="tofu_head_eval.json")
    args = ap.parse_args()
    t0 = time.time()

    with open(os.path.join(ROOT, "configs", "tofu10.yaml")) as f:
        raw = yaml.safe_load(f)
    raw.update(device=args.device, tokenizer=raw["base"])  # TOFU checkpoint ships the tokenizer
    cfg = EditConfig(**raw)

    if os.path.exists(args.cache):
        cache = torch.load(args.cache)
    else:
        model, tok = load_model(cfg)
        cache = build_cache(cfg, model, tok, args.cache)
        del model
        if args.device == "mps":
            torch.mps.empty_cache()
    print(f"[{time.time()-t0:.0f}s] hidden states: " + ", ".join(
        f"{k} {v['n_ex']} ex / {v['H'].shape[1]} pos" for k, v in cache["sets"].items()), flush=True)

    ed = HeadEditor(cache, args.device)
    print(f"[{time.time()-t0:.0f}s] factorised; {int(ed.keep.sum())} positions with alpha > 0, "
          f"{len(ed.rows)} edited rows", flush=True)

    results = {"original": evaluate(cache["W0"], cache, args.device), "runs": []}
    print(f"[{time.time()-t0:.0f}s] original: {fmt(results['original'])}", flush=True)
    for beta in args.betas:
        if "GROM" in args.methods:
            W, _ = ed.grom(beta)
            r = {"method": "GROM", "beta": beta, **evaluate(W, cache, args.device)}
            results["runs"].append(r)
            print(f"[{time.time()-t0:.0f}s] GROM        beta={beta:<3g} {fmt(r)}", flush=True)
        for q in [m for m in args.methods if m in QUANT]:
            W, km = ed.igrom(beta, q)
            r = {"method": f"I-GROM {q}", "beta": beta, "kappa_mean": km,
                 **evaluate(W, cache, args.device)}
            results["runs"].append(r)
            print(f"[{time.time()-t0:.0f}s] I-GROM {q:<4} beta={beta:<3g} {fmt(r)}  (mean kappa {km:.2f})",
                  flush=True)

    viol = sum(r[f"attack_{q}_violations"] for r in results["runs"] + [results["original"]] for q in QUANT)
    results["total_violations"] = viol
    path = os.path.join(ROOT, "results", args.out)
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\ncertificate violations under real quantization: {viol}")
    print(f"done in {time.time()-t0:.0f}s -> {path}")


def fmt(r):
    return (f"forget prob {r['forget_prob']:.3f} extr {r['forget_extr']:.3f} | "
            f"utility {r['utility']:.3f} (ret {r['retain_perturbed_prob']:.3f} "
            f"auth {r['real_authors_perturbed_prob']:.3f} wf {r['world_facts_perturbed_prob']:.3f}) | "
            f"cert int8 {r['cert_int8']:.3f} int4 {r['cert_int4']:.3f} | "
            f"attack extr int8 {r['attack_int8_extr']:.3f} int4 {r['attack_int4_extr']:.3f}")


if __name__ == "__main__":
    main()
