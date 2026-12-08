"""The GROM edit: one closed-form update per edited layer, gradient-free throughout.

For each layer in the selected band, in order:

    1. collect the forget and retain keys with two forward passes,
    2. build the unlearning target,
    3. solve the ridge system in closed form (Theorem 1),
    4. add the resulting P* to `down_proj.weight`.

Layers are edited sequentially and the keys are recomputed after each edit, so every
layer sees the partially edited model.
"""
import time
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import (corpus_windows, flat_counts, tofu_pairs, token_counts,
                   tokenize_pairs)
from .keys import forward_collect
from .solver import solve_dtype, solve_update
from .targets import (corruption_B, corruption_direction, specificity_alpha,
                      suppression_D, unit_unembeddings)


@dataclass
class EditConfig:
    """One benchmark configuration; see `configs/*.yaml` for the reported settings."""
    name: str
    base: str
    tokenizer: str

    # data ---------------------------------------------------------------------
    kind: str                                  # "tofu" | "corpus"
    template: str = "llama3"                   # tofu only
    forget_split: str = ""                     # tofu only
    retain_splits: List[str] = field(default_factory=list)
    forget_jsonl: str = ""                     # corpus only
    retain_jsonl: str = ""
    n_docs: int = 2000
    win: int = 400

    # edit ---------------------------------------------------------------------
    layers: List[int] = field(default_factory=list)
    target: str = "suppress"                   # "suppress" | "rmu"
    strength: float = 0.0                      # beta (suppress) or c (rmu)
    w_r: float = 1.0
    rho: float = 0.03

    # key budget ---------------------------------------------------------------
    forget_cols: int = 20000
    retain_cols: int = 40000
    batch_size: int = 16

    seed: int = 0
    device: str = "cuda"


def load_model(cfg: EditConfig):
    """Load the target checkpoint and untie the LM head.

    Untying matters because several targets read the LM head as the unembedding basis;
    with tied weights an edit would silently alter the input embeddings as well.
    """
    tok = AutoTokenizer.from_pretrained(cfg.tokenizer)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base, dtype=torch.bfloat16, attn_implementation="sdpa")
    except TypeError:  # transformers < 5 spells it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model = model.to(cfg.device).eval()
    model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())
    model.config.tie_word_embeddings = False
    return model, tok


def build_data(cfg: EditConfig, tok, vocab_size: int):
    """Return (forget_ids, forget_lens, forget_gold, retain_ids, retain_lens, alpha).

    `alpha` is the vocabulary-sized specificity weight, or None for the `rmu` target,
    which does not look at tokens at all.
    """
    if cfg.kind == "tofu":
        forget = tofu_pairs(cfg.forget_split)
        retain = []
        for split in cfg.retain_splits:
            part = tofu_pairs(split)
            retain += part
            print(f"  retain anchor {split}: {len(part)} pairs", flush=True)
        fi, fl, fg = tokenize_pairs(tok, forget, True, cfg.template)
        ri, rl, _ = tokenize_pairs(tok, retain, False, cfg.template)
        retain_counts = token_counts(tok, [a for _, a in retain], vocab_size)
    elif cfg.kind == "corpus":
        fi, fl, fg = corpus_windows(tok, cfg.forget_jsonl, cfg.n_docs, cfg.win, cfg.forget_cols)
        ri, rl, rg = corpus_windows(tok, cfg.retain_jsonl, cfg.n_docs, cfg.win, cfg.retain_cols)
        retain_counts = flat_counts(rg, vocab_size)
    else:
        raise ValueError(f"unknown data kind: {cfg.kind}")

    print(f"  forget sequences={len(fi)} retain sequences={len(ri)}", flush=True)
    alpha = None
    if cfg.target == "suppress":
        alpha = specificity_alpha(flat_counts(fg, vocab_size), retain_counts).float().to(cfg.device)
    return fi, fl, fg, ri, rl, alpha


def apply_grom(cfg: EditConfig, model, tok) -> None:
    """Apply the closed-form edit to `model` in place."""
    t0 = time.time()
    vocab_size, d_model = model.lm_head.weight.shape
    uhat = unit_unembeddings(model)

    fi, fl, fg, ri, rl, alpha = build_data(cfg, tok, vocab_size)
    flat_gold = torch.tensor([g for gs in fg for g in gs]).to(cfg.device)
    if alpha is not None:
        print(f"[{time.time()-t0:.0f}s] mean alpha over forget positions="
              f"{alpha[flat_gold].mean():.3f}", flush=True)

    for layer in cfg.layers:
        down_proj = model.model.layers[layer].mlp.down_proj
        Kf, idx = forward_collect(model, tok, fi, fl, cfg.device, module=down_proj,
                                  bs=cfg.batch_size, max_cols=cfg.forget_cols)
        Kr, _ = forward_collect(model, tok, ri, rl, cfg.device, module=down_proj,
                                bs=cfg.batch_size, max_cols=cfg.retain_cols)

        if cfg.target == "suppress":
            gold = flat_gold[idx.to(cfg.device)] if idx is not None else flat_gold
            D = suppression_D(uhat, alpha, gold, cfg.strength)
            P = solve_update(Kf, Kr, cfg.w_r, cfg.rho, cfg.device, D=D)
        else:
            u = corruption_direction(down_proj.weight.shape[0], cfg.seed, cfg.device)
            B = corruption_B(u, Kf.to(cfg.device, solve_dtype(cfg.device)), cfg.strength)
            P = solve_update(Kf, Kr, cfg.w_r, cfg.rho, cfg.device, B=B)

        down_proj.weight.data.add_(P.to(down_proj.weight.dtype))
        print(f"[{time.time()-t0:.0f}s] edited layer {layer}: keys={tuple(Kf.shape)} "
              f"||P||_F={P.float().norm():.3f}", flush=True)

    print(f"[{time.time()-t0:.0f}s] edit complete ({len(cfg.layers)} layer(s))", flush=True)


def save(model, tok, out_dir: str) -> None:
    """Write a standard Hugging Face checkpoint.

    Only the edited `down_proj` weights differ from the target model, so the result
    loads with a plain `AutoModelForCausalLM.from_pretrained` and can be handed to any
    evaluation harness unchanged.
    """
    import os
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"saved unlearned checkpoint to {out_dir}", flush=True)
