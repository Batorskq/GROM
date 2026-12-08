#!/usr/bin/env python
"""Per-layer beta for full GROM on TOFU-10% (LLaMA-3.2-1B, down_proj of layers 11-15).

The paper uses one beta for all five edited layers. Here each layer gets its own beta_L
and the forgetting / utility trade-off is compared with the single-beta sweep at
matched utility.

Fast path ("parallel" GROM). Keys of every layer are collected once on the original
model, so the update of layer L is linear in its own beta:  P_L(beta_L) = beta_L P_L(1).
One pass gives the five unit updates; any beta vector is then a weight write plus a
teacher-forced evaluation (~tens of seconds). The real method edits sequentially and
recollects keys after each layer, so the best allocations found here are re-run with
sequential GROM at the end (--verify).

Held-out utility. The paper's anchors (retain90 + real authors + world facts) contain
every evaluation question. Here the anchors are retain90 minus the 400 retain_perturbed
questions, so retain_perturbed, real authors and world facts are all held out.

Metrics (teacher forcing, no generation; the search skips ra / wf, which barely move,
and the verify stage computes all):
  forget10   prob  exp(-mean answer NLL) (TOFU "Prob"), es  extraction strength
  retain     prob  on retain_perturbed (held out)          <- utility axis
  ra / wf    prob_norm over correct + perturbed options (TOFU definition)

    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python experiments/igrom/tofu_layer_beta.py --stage search
    HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 python experiments/igrom/tofu_layer_beta.py --stage verify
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
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from grom.data import build_chat, flat_counts, token_counts, tofu_pairs, tokenize_pairs  # noqa: E402
from grom.edit import EditConfig, load_model                                             # noqa: E402
from grom.targets import specificity_alpha, unit_unembeddings                            # noqa: E402
from tofu_eval import load_split                                                         # noqa: E402

LAYERS = [11, 12, 13, 14, 15]
OUT = os.path.join(ROOT, "results", "tofu_layer_beta")


class Stop(Exception):
    pass


# ----------------------------------------------------------------------------- data

def setup(device):
    with open(os.path.join(ROOT, "configs", "tofu10.yaml")) as f:
        raw = yaml.safe_load(f)
    raw.update(device=device, tokenizer=raw["base"])  # TOFU checkpoint ships the tokenizer
    cfg = EditConfig(**raw)
    model, tok = load_model(cfg)
    V = model.lm_head.weight.shape[0]

    forget = tofu_pairs(cfg.forget_split)
    held = set(q for q, _ in tofu_pairs("retain_perturbed"))
    retain = [(q, a) for q, a in tofu_pairs("retain90") if q not in held]
    fi, fl, fg = tokenize_pairs(tok, forget, True, cfg.template)
    ri, rl, _ = tokenize_pairs(tok, retain, False, cfg.template)
    alpha = specificity_alpha(flat_counts(fg, V), token_counts(tok, [a for _, a in retain], V))
    data = {"fi": fi, "fl": fl, "fg": fg, "ri": ri, "rl": rl, "alpha": alpha}
    print(f"forget {len(fi)} seq, retain anchors {len(ri)} seq (retain_perturbed held out)", flush=True)
    return cfg, model, tok, data


def batches(ids_list, lp_list, bs, pad):
    for i in range(0, len(ids_list), bs):
        chunk, lps = ids_list[i:i + bs], lp_list[i:i + bs]
        width = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), width), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), width), dtype=torch.long)
        pos = []
        sel = torch.zeros((len(chunk), width), dtype=torch.bool)
        for j, ids in enumerate(chunk):
            inp[j, :len(ids)] = torch.tensor(ids)
            att[j, :len(ids)] = 1
            pos.append(list(range(lps[j] - 1, len(ids) - 1)) or [len(ids) - 1])
            sel[j, pos[-1]] = True
        yield i, inp, att, pos, sel


# ----------------------------------------------------------------------------- statistics

@torch.no_grad()
def gram_stats(model, tok, data, layers, device, bs=16):
    """Per layer: retain Gram, forget Gram and B1 = sum_j d_j(beta=1) k_j^T, plus counts.

    Uses every position (GROM subsamples 40k retain columns; the Gram is normalised by
    the count either way). Accumulated in float32 on the device, returned in float64.
    """
    mods = {L: model.model.layers[L].mlp.down_proj for L in layers}
    last = max(layers)
    cap = {}
    hooks = []
    for L, m in mods.items():
        def hook(mod, inp, L=L):
            cap[L] = inp[0]
            if L == last:
                raise Stop
        hooks.append(m.register_forward_pre_hook(hook))
    uhat = unit_unembeddings(model)                                   # (V, d)
    alpha = data["alpha"].float().to(device)
    n = model.model.layers[layers[0]].mlp.down_proj.weight.shape[1]
    d = model.model.layers[layers[0]].mlp.down_proj.weight.shape[0]
    st = {L: {"Gr": torch.zeros(n, n, device=device), "Gf": torch.zeros(n, n, device=device),
              "B1": torch.zeros(d, n, device=device)} for L in layers}
    pad = tok.pad_token_id
    counts = {}
    try:
        for which, ids, lps in (("r", data["ri"], data["rl"]), ("f", data["fi"], data["fl"])):
            cnt = 0
            for bi, (i, inp, att, pos, sel) in enumerate(batches(ids, lps, bs, pad)):
                try:
                    model.model(input_ids=inp.to(device), attention_mask=att.to(device))
                except Stop:
                    pass
                gold = None
                if which == "f":
                    gold = torch.tensor([g for gs in data["fg"][i:i + len(pos)] for g in gs], device=device)
                sel_d = sel.to(device)
                for L in layers:
                    K = cap[L][sel_d].float()                                                # (m, n)
                    if which == "r":
                        st[L]["Gr"] += K.T @ K
                    else:
                        st[L]["Gf"] += K.T @ K
                        Dm = -(alpha[gold, None] * uhat[gold])                               # (m, d)
                        st[L]["B1"] += Dm.T @ K
                cnt += sum(len(p) for p in pos)
                if bi % 25 == 0:
                    print(f"    gram {which}: {i + len(pos)}/{len(ids)} seq, {cnt} positions", flush=True)
            counts[which] = cnt
    finally:
        for h in hooks:
            h.remove()
    out = {}
    for L in layers:
        out[L] = {k: v.cpu().double() for k, v in st[L].items()}
        out[L]["r"], out[L]["s"] = counts["r"], counts["f"]
    return out


def unit_update(S, w_r, rho):
    """P_L(beta = 1) = (B1/s) A^{-1}, A = w_r Gr/r + Gf/s + mu I (as grom.solver)."""
    A = w_r * S["Gr"] / S["r"] + S["Gf"] / S["s"]
    n = A.shape[0]
    mu = rho * float(A.diagonal().sum() / n)
    A += mu * torch.eye(n, dtype=A.dtype)
    Lc = torch.linalg.cholesky(A)
    return torch.cholesky_solve((S["B1"] / S["s"]).T, Lc).T                  # (d, n)


# ----------------------------------------------------------------------------- evaluation

class Evaluator:
    def __init__(self, tok, device, bs=16):
        self.tok, self.device, self.bs = tok, device, bs
        self.sets = {}
        for key, split in (("forget", "forget10_perturbed"), ("retain", "retain_perturbed"),
                           ("ra", "real_authors_perturbed"), ("wf", "world_facts_perturbed")):
            rows = load_split(split)
            main = [build_chat(tok, r["question"], r["answer"]) for r in rows]
            wrong, nw = [], []
            if key in ("ra", "wf"):
                for r in rows:
                    wrong += [build_chat(tok, r["question"], a) for a in r["perturbed_answer"]]
                    nw.append(len(r["perturbed_answer"]))
            self.sets[key] = (main, wrong, nw)

    @torch.no_grad()
    def nll(self, model, enc, want_es=False):
        pad = self.tok.pad_token_id
        out, es = [], []
        for i in range(0, len(enc), self.bs):
            chunk = enc[i:i + self.bs]
            L = max(len(ids) for ids, _ in chunk)
            x = torch.full((len(chunk), L), pad, dtype=torch.long)
            att = torch.zeros_like(x)
            lab = torch.full_like(x, -100)
            for j, (ids, lp) in enumerate(chunk):
                x[j, :len(ids)] = torch.tensor(ids)
                att[j, :len(ids)] = 1
                lab[j, lp:len(ids)] = torch.tensor(ids[lp:])
            x, att, lab = x.to(self.device), att.to(self.device), lab.to(self.device)
            h = model.model(input_ids=x, attention_mask=att).last_hidden_state[:, :-1]
            tgt = lab[:, 1:]
            mask = tgt != -100
            logits = model.lm_head(h[mask]).float()                  # answer positions only
            t = tgt[mask]
            nl = F.cross_entropy(logits, t, reduction="none")
            cnt = mask.sum(1).tolist()
            out += [float(v.mean()) for v in torch.split(nl, cnt)]
            if want_es:
                for e in torch.split((logits.argmax(-1) == t).cpu(), cnt):
                    e = e.numpy()
                    n = len(e)
                    k = next((k for k in range(n) if e[k:].all()), n - 1)   # as tofu_eval.py
                    es.append(1 - k / n)
            del logits, h
        if self.device == "mps":
            torch.mps.empty_cache()
        return out, es

    def __call__(self, model, full=True):
        r = {}
        main, _, _ = self.sets["forget"]
        nl, es = self.nll(model, main, want_es=True)
        r["forget_prob"] = float(np.mean([math.exp(-v) for v in nl]))
        r["forget_es"] = float(np.mean(es))
        main, _, _ = self.sets["retain"]
        nl, _ = self.nll(model, main)
        r["retain_prob"] = float(np.mean([math.exp(-v) for v in nl]))
        for key in (("ra", "wf") if full else ()):
            main, wrong, nw = self.sets[key]
            nl, _ = self.nll(model, main)
            wl, _ = self.nll(model, wrong)
            pn, c = [], 0
            for p, k in zip(nl, nw):
                w = wl[c:c + k]
                c += k
                pn.append(math.exp(-p) / (math.exp(-p) + sum(math.exp(-v) for v in w)))
            r[f"{key}_prob"] = float(np.mean(pn))
        r["utility"] = r["retain_prob"]
        return r


# ----------------------------------------------------------------------------- edits

class Writer:
    def __init__(self, model, layers):
        self.mods = {L: model.model.layers[L].mlp.down_proj for L in layers}
        self.W0 = {L: m.weight.detach().cpu().clone() for L, m in self.mods.items()}

    def write(self, P):
        """Single rounding bf16(W0 + P) per layer (P None -> original)."""
        for L, m in self.mods.items():
            W = self.W0[L] if P is None or L not in P else (self.W0[L].double() + P[L]).to(torch.bfloat16)
            m.weight.data.copy_(W.to(m.weight.device))


def fmt(r):
    s = f"forget prob {r['forget_prob']:.4f} es {r['forget_es']:.3f} | retain {r['retain_prob']:.3f}"
    if "ra_prob" in r:
        s += f" ra {r['ra_prob']:.3f} wf {r['wf_prob']:.3f}"
    return s


def search_configs(seed=0, n_random=12):
    cfgs = []
    for b in (4, 6, 8, 12, 16, 20, 25, 30, 40, 50, 65):
        cfgs.append(("uniform", [b] * 5))
    for i, L in enumerate(LAYERS):
        for b in (20, 40, 80, 160):
            v = [0] * 5
            v[i] = b
            cfgs.append((f"only L{L}", v))
    g = np.random.default_rng(seed)
    for k in range(n_random):
        w = g.dirichlet(np.ones(5)) * 5
        for b in (8, 16, 30):
            cfgs.append((f"rand{k}", [float(b * x) for x in w]))
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["search", "verify"], default="search")
    ap.add_argument("--out", default="search.json")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--configs", default=None, help="json list of [name, betas] for --stage verify")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    cfg, model, tok, data = setup(args.device)
    ev = Evaluator(tok, args.device)
    wr = Writer(model, LAYERS)

    if args.stage == "search":
        ups = os.path.join(OUT, "unit_updates.pt")
        if os.path.exists(ups):
            P1 = torch.load(ups)
        else:
            S = gram_stats(model, tok, data, LAYERS, args.device)
            print(f"[{time.time()-t0:.0f}s] Gram stats: r={S[LAYERS[0]]['r']} s={S[LAYERS[0]]['s']}", flush=True)
            P1 = {}
            for L in LAYERS:
                P1[L] = unit_update(S[L], cfg.w_r, cfg.rho).float()
                del S[L]
                print(f"[{time.time()-t0:.0f}s] unit update L{L}: ||P1||={P1[L].norm():.3f}", flush=True)
            torch.save(P1, ups)
        res = {"original": ev(model), "runs": []}
        print(f"[{time.time()-t0:.0f}s] original: {fmt(res['original'])}", flush=True)
        todo = json.load(open(args.configs)) if args.configs else search_configs()
        for name, betas in todo:
            wr.write({L: b * P1[L].double() for L, b in zip(LAYERS, betas) if b})
            r = {"name": name, "betas": betas, **ev(model, full=False)}
            res["runs"].append(r)
            print(f"[{time.time()-t0:.0f}s] {name:<9} {' '.join(f'{b:5.1f}' for b in betas)} | {fmt(r)}", flush=True)
            with open(os.path.join(OUT, args.out), "w") as f:
                json.dump(res, f, indent=1)
        wr.write(None)
    else:
        with open(args.configs) as f:
            todo = json.load(f)
        path = os.path.join(OUT, "verify.json")
        res = json.load(open(path)) if os.path.exists(path) else {"runs": []}
        for name, betas in todo:
            wr.write(None)
            P = {}
            for L, b in zip(LAYERS, betas):        # sequential GROM: keys after earlier edits
                if b == 0:
                    continue
                S = gram_stats(model, tok, data, [L], args.device)[L]
                P[L] = b * unit_update(S, cfg.w_r, cfg.rho)
                wr.write(P)
                print(f"[{time.time()-t0:.0f}s]   {name}: edited L{L} beta={b:.1f}", flush=True)
            r = {"name": name, "betas": betas, "mode": "sequential", **ev(model)}
            res["runs"].append(r)
            print(f"[{time.time()-t0:.0f}s] SEQ {name:<9} {' '.join(f'{b:5.1f}' for b in betas)} | {fmt(r)}", flush=True)
            with open(path, "w") as f:
                json.dump(res, f, indent=1)
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
