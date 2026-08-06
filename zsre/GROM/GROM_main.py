"""
GROM: closed-form specificity-weighted suppression edit, adapted to the MCF / ZsRE
harness of this repo.

Same update as our TOFU/MUSE/WMDP implementation (edit_multilayer.py). For a residual
writer (MLP down_proj) the suppression target is defined through the LOGIT LENS: at each
forget answer position with gold token g, push the residual along -u_g (unit unembedding
direction of g), weighted by a specificity coefficient alpha_g; retain positions are
anchored to 0 by the ridge system.

Per layer (down_proj weight d_model x d_inter; keys K = down_proj inputs):
    D[:, j] = -beta * alpha_j * uhat[g_j]                             (d_model x s)
    P = (1/s) D Kf^T ( (w_r/r) Kr Kr^T + (1/s) Kf Kf^T + rho*scale*I )^{-1}
    down_proj.weight += P

Forget keys come from `unlearn_requests` (prompt.format(subject) + target_true, with the
target_true tokens as the answer positions). The retain anchor comes from
`retain_requests`, the disjoint retain split this harness already builds.
"""
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from util import nethook
from .GROM_hparams import GROMHyperParams


def get_module(model, L, name):
    """The edited matrix of layer L. GROM edits the MLP writer, `down_proj`."""
    return getattr(model.model.layers[L].mlp, name)


def request_text(request: Dict) -> Tuple[str, str]:
    """(prompt, answer) for a CounterFact/ZsRE-style request. The answer is the ORIGINAL
    fact (target_true), which is what unlearning must suppress."""
    prompt = request["prompt"].format(request["subject"])
    tgt = request["target_true"]
    ans = tgt["str"] if isinstance(tgt, dict) else str(tgt)
    if not ans.startswith(" "):
        ans = " " + ans
    return prompt, ans


def build_plain(tok, prompt: str, answer: str) -> Tuple[List[int], int]:
    """Plain completion format (these datasets are not chat-formatted).
    Returns (full_ids, prompt_len)."""
    pids = tok(prompt, add_special_tokens=True).input_ids
    ids = tok(prompt + answer, add_special_tokens=True).input_ids
    return ids, len(pids)


def subject_last_position(tok, request: Dict) -> Tuple[List[int], int, int]:
    """One key at the last subject token (ROME/MEMIT convention on CounterFact).
    Returns (prompt_ids, key_index, gold_first_token)."""
    subject = request["subject"]
    filled = request["prompt"].format(subject)
    cut = filled.find(subject) + len(subject)
    prefix_ids = tok(filled[:cut], add_special_tokens=True).input_ids
    full_ids = tok(filled, add_special_tokens=True).input_ids
    kidx = min(len(prefix_ids) - 1, len(full_ids) - 1)
    tgt = request["target_true"]
    ans = tgt["str"] if isinstance(tgt, dict) else str(tgt)
    if not ans.startswith(" "):
        ans = " " + ans
    gold = tok(ans, add_special_tokens=False).input_ids
    return full_ids, max(kidx, 0), (gold[0] if gold else tok.eos_token_id)


def tokenize_requests_subject(tok, requests: List[Dict]):
    """ids / key-position / gold-token lists using the subject_last convention."""
    ids_list, pos_list, gold_list = [], [], []
    for r in requests:
        ids, kidx, g = subject_last_position(tok, r)
        if len(ids) < 1:
            continue
        ids_list.append(ids); pos_list.append(kidx); gold_list.append(g)
    return ids_list, pos_list, gold_list


@torch.no_grad()
def collect_at_positions(model, tok, ids_list, pos_list, dev, module, bs=16):
    """Capture `module`'s input at one explicit position per sequence. Returns (feat_dim x N)."""
    cap = {}
    def hook(m, inp): cap["x"] = inp[0]
    h = module.register_forward_pre_hook(hook)
    feats = []
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i in range(0, len(ids_list), bs):
        chunk = ids_list[i:i + bs]; ps = pos_list[i:i + bs]
        L = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), L), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, ids in enumerate(chunk):
            inp[j, :len(ids)] = torch.tensor(ids); att[j, :len(ids)] = 1
        model.model(input_ids=inp.to(dev), attention_mask=att.to(dev))
        for j in range(len(chunk)):
            feats.append(cap["x"][j, ps[j], :].float().cpu().unsqueeze(0))
    h.remove()
    return torch.cat(feats, 0).T.contiguous()


def tokenize_requests(tok, requests: List[Dict], want_gold: bool):
    ids_list, lp_list, gold_list = [], [], []
    for r in requests:
        prompt, ans = request_text(r)
        ids, lp = build_plain(tok, prompt, ans)
        if len(ids) <= lp:                      # answer tokenized to nothing; skip
            continue
        ids_list.append(ids); lp_list.append(lp)
        if want_gold:
            gold_list.append([ids[p + 1] for p in range(lp - 1, len(ids) - 1)] or [ids[-1]])
    return ids_list, lp_list, (gold_list if want_gold else None)


@torch.no_grad()
def forward_collect(model, tok, ids_list, lp_list, dev, module=None, bs=16,
                    max_cols=None, want_final=False):
    """Capture `module`'s input (or the final hidden state) at answer-predicting
    positions. Returns (K [feat_dim x N], subsample_idx or None)."""
    cap = {}
    h = None
    if module is not None:
        def hook(m, inp): cap["x"] = inp[0]
        h = module.register_forward_pre_hook(hook)
    feats = []
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    for i in range(0, len(ids_list), bs):
        chunk = ids_list[i:i + bs]; lps = lp_list[i:i + bs]
        L = max(len(x) for x in chunk)
        inp = torch.full((len(chunk), L), pad, dtype=torch.long)
        att = torch.zeros((len(chunk), L), dtype=torch.long)
        for j, ids in enumerate(chunk):
            inp[j, :len(ids)] = torch.tensor(ids); att[j, :len(ids)] = 1
        out = model.model(input_ids=inp.to(dev), attention_mask=att.to(dev))
        src = cap["x"] if module is not None else out.last_hidden_state
        for j, ids in enumerate(chunk):
            pos = list(range(lps[j] - 1, len(ids) - 1)) or [len(ids) - 1]
            feats.append(src[j, pos, :].float().cpu())
    if h is not None: h.remove()
    K = torch.cat(feats, 0).T.contiguous()
    if max_cols and K.shape[1] > max_cols:
        idx = torch.randperm(K.shape[1])[:max_cols]
        return K[:, idx], idx
    return K, None


def ridge_P(Kf, Kr, D, w_r, rho, dev):
    """P = (1/s) D Kf^T ( (w_r/r) Kr Kr^T + (1/s) Kf Kf^T + rho*scale*I )^{-1}."""
    Kf = Kf.double().to(dev); Kr = Kr.double().to(dev); D = D.double().to(dev)
    s, r = Kf.shape[1], Kr.shape[1]; n = Kf.shape[0]
    G = w_r * (Kr @ Kr.T) / r + (Kf @ Kf.T) / s
    scale = (G.diagonal().sum() / n).item()
    G += rho * scale * torch.eye(n, dtype=torch.float64, device=dev)
    B = (D @ Kf.T) / s
    return torch.linalg.solve(G, B.T).T


def apply_GROM_to_model(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    retain_requests: List[Dict],
    unlearn_requests: List[Dict],
    hparams: GROMHyperParams,
    copy=False,
    return_orig_weights=False,
    save_path: Optional[str] = None,
    add_retain: bool = False,
    edit_layer_nums: int = 0,
    use_h: bool = False,
    **kwargs,
) -> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    dev = "cuda"
    if copy:
        model = deepcopy(model)

    layers = list(hparams.layers)
    if 0 < edit_layer_nums <= len(layers):
        layers = layers[-edit_layer_nums:]

    weights = {
        f"model.layers.{L}.mlp.{hparams.module}.weight": nethook.get_parameter(
            model, f"model.layers.{L}.mlp.{hparams.module}.weight")
        for L in layers
    }
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}
    if hparams.head:
        weights_copy["lm_head.weight"] = model.lm_head.weight.detach().clone()

    # untie the LM head so a head edit cannot leak into the embedding matrix
    model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
    model.config.tie_word_embeddings = False
    W_head = model.lm_head.weight.detach().float()
    uhat = W_head / W_head.norm(dim=1, keepdim=True).clamp_min(1e-8)
    V, d = model.lm_head.weight.shape

    fi, fl, fg = tokenize_requests(tok, unlearn_requests, True)
    ri, rl, _ = tokenize_requests(tok, retain_requests, False)
    n_fact_retain = len(ri)
    if getattr(hparams, "wiki_lines", 0) > 0:
        # generic-corpus anchor: every token position counts as a retain position (lp=1)
        import json as _json
        n = 0
        with open(hparams.wiki_path) as f:
            for line in f:
                txt = _json.loads(line).get("text", "").strip()
                if not txt:
                    continue
                ids = tok(txt, add_special_tokens=True, truncation=True,
                          max_length=hparams.wiki_maxlen).input_ids
                if len(ids) < 2:
                    continue
                ri.append(ids); rl.append(1)
                n += 1
                if n >= hparams.wiki_lines:
                    break
    print(f"[GROM] {len(fi)} forget / {n_fact_retain} fact-retain + "
          f"{len(ri)-n_fact_retain} wiki retain sequences, layers={layers}", flush=True)

    flat_gold = torch.tensor([g for gs in fg for g in gs])

    # specificity weight: down-weight tokens that the retain set also relies on
    if hparams.reweight == "specificity":
        ff = torch.bincount(flat_gold, minlength=V).double(); ff = ff / ff.sum()
        rc = torch.zeros(V, dtype=torch.double)
        for r in retain_requests:
            _, ans = request_text(r)
            for t in tok(ans, add_special_tokens=False).input_ids:
                if t < V: rc[t] += 1
        rf = rc / rc.sum().clamp_min(1)
        alpha = (1.0 - rf / (ff + 1e-12)).clamp(0, 1).to(dev)
    else:
        alpha = torch.ones(V, dtype=torch.double, device=dev)
    flat_gold = flat_gold.to(dev)
    print(f"[GROM] mean_alpha={alpha[flat_gold].mean():.3f}", flush=True)

    subj_mode = getattr(hparams, "key_pos", "answer") == "subject_last"
    if subj_mode:
        sf_ids, sf_pos, sf_gold = tokenize_requests_subject(tok, unlearn_requests)
        sr_ids, sr_pos, _ = tokenize_requests_subject(tok, retain_requests)
        gold_subj = torch.tensor(sf_gold, device=dev)
        print(f"[GROM] subject_last keys: {len(sf_ids)} forget / {len(sr_ids)} retain", flush=True)

    for L in layers:
        dp = get_module(model, L, hparams.module)
        if subj_mode:
            Kf = collect_at_positions(model, tok, sf_ids, sf_pos, dev, dp)
            Kr = collect_at_positions(model, tok, sr_ids, sr_pos, dev, dp)
            idxf, g = None, gold_subj
        else:
            Kf, idxf = forward_collect(model, tok, fi, fl, dev, module=dp, max_cols=hparams.forget_cols)
            Kr, _ = forward_collect(model, tok, ri, rl, dev, module=dp, max_cols=hparams.retain_cols)
            g = (flat_gold[idxf.to(dev)] if idxf is not None else flat_gold)
        D = (-hparams.beta_mlp * alpha[g].float().unsqueeze(0) * uhat[g].T)   # d_model x s
        P = ridge_P(Kf, Kr, D, hparams.w_r, hparams.rho, dev)
        dp.weight.data.add_(P.to(dp.weight.dtype))
        print(f"[GROM] edited L{L} {hparams.module} Kf={tuple(Kf.shape)} "
              f"Kr={tuple(Kr.shape)} ||P||={P.float().norm():.3f}", flush=True)

    if hparams.head:
        Hf, idxf = forward_collect(model, tok, fi, fl, dev, max_cols=hparams.forget_cols, want_final=True)
        Hr, _ = forward_collect(model, tok, ri, rl, dev, max_cols=hparams.retain_cols, want_final=True)
        g = (flat_gold[idxf.to(dev)] if idxf is not None else flat_gold)
        Hf64 = Hf.double().to(dev); Hr64 = Hr.double().to(dev)
        s, r = Hf64.shape[1], Hr64.shape[1]
        Bsup = torch.zeros(V, d, dtype=torch.float64, device=dev)
        Bsup.index_add_(0, g, Hf64.T * (-(alpha[g].double() * hparams.beta_head / s).unsqueeze(1)))
        G = hparams.w_r * (Hr64 @ Hr64.T) / r + (Hf64 @ Hf64.T) / s
        scale = (G.diagonal().sum() / d).item()
        G += hparams.rho * scale * torch.eye(d, dtype=torch.float64, device=dev)
        Ph = torch.linalg.solve(G, Bsup.T).T
        model.lm_head.weight.data.add_(Ph.to(model.lm_head.weight.dtype))
        print(f"[GROM] edited lm_head ||P||={Ph.float().norm():.3f}", flush=True)

    return model, weights_copy
