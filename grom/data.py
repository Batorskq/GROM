"""Forget and retain data in the two shapes GROM supports.

* question-answer pairs (TOFU), chat-formatted exactly as the open-unlearning
  evaluation formats them, so the keys are collected in the same distribution the
  benchmark scores;
* an unlabelled corpus of documents (MUSE, WMDP), sliced into fixed-length windows.
"""
import json
from typing import List, Tuple

import torch

SYSTEM_PROMPT = "You are a helpful assistant."
DATE_STRING = "10 Apr 2025"


def tofu_pairs(split: str) -> List[Tuple[str, str]]:
    """(question, answer) pairs of a TOFU split, straight from the Hub."""
    from datasets import load_dataset
    ds = load_dataset("locuslab/TOFU", split)["train"]
    return [(e["question"], e["answer"]) for e in ds]


def _as_ids(out) -> List[int]:
    """apply_chat_template returns a list in transformers 4.x, a BatchEncoding in 5.x."""
    if hasattr(out, "keys") and "input_ids" in out:
        out = out["input_ids"]
    return list(out)


def build_chat(tok,question: str, answer: str, template: str = "llama3"):
    """Return (token_ids, prompt_len) in the benchmark's own prompt format."""
    if template == "llama2":  # raw [INST] format, apply_chat_template=False
        prompt = "[INST] " + question + " [/INST]"
        pids = tok(prompt, add_special_tokens=True).input_ids
        ids = tok(prompt + answer, add_special_tokens=True).input_ids
        if ids[-1] != tok.eos_token_id:
            ids = ids + [tok.eos_token_id]
        return ids, len(pids)

    chat = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer}]
    ids = _as_ids(tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=False,
                                          date_string=DATE_STRING))
    pids = _as_ids(tok.apply_chat_template(chat[:-1], tokenize=True, add_generation_prompt=True,
                                           date_string=DATE_STRING))
    if ids[-1] != tok.eos_token_id:
        ids = ids + [tok.eos_token_id]
    return ids, len(pids)


def tokenize_pairs(tok, pairs, want_gold: bool, template: str = "llama3"):
    """Tokenize QA pairs into (ids_list, prompt_lens, gold_tokens_per_example)."""
    ids_list, lp_list, gold_list = [], [], []
    for q, a in pairs:
        ids, lp = build_chat(tok, q, a, template)
        ids_list.append(ids)
        lp_list.append(lp)
        if want_gold:
            gold_list.append([ids[p + 1] for p in range(lp - 1, len(ids) - 1)] or [ids[-1]])
    return ids_list, lp_list, (gold_list if want_gold else None)


def read_documents(path: str, n_docs: int) -> List[str]:
    """The first `n_docs` documents of a JSONL corpus.

    One JSON object per line with a "text" field (a bare JSON string is also accepted).
    """
    texts = []
    with open(path) as f:
        for li, line in enumerate(f):
            if li >= n_docs:
                break
            obj = json.loads(line)
            if isinstance(obj, dict):
                texts.append(obj.get("text") or obj.get("response") or "")
            else:
                texts.append(obj)
    return texts


def text_windows(tok, texts: List[str], win: int, max_cols: int):
    """Slice documents into `win`-token windows until `max_cols` positions are covered.

    Returns (ids_list, lp_list, gold_list) with lp=1 throughout, so every position of
    every window becomes a key.
    """
    ids_list, gold_list = [], []
    need = max_cols
    for txt in texts:
        if need <= 0:
            break
        ids = tok(txt, add_special_tokens=True, truncation=True, max_length=4096).input_ids
        for start in range(0, len(ids) - 1, win):
            w = ids[start:start + win + 1]
            if len(w) < 8:
                continue
            ids_list.append(w)
            gold_list.append(w[1:])
            need -= (len(w) - 1)
            if need <= 0:
                break
    return ids_list, [1] * len(ids_list), gold_list


def corpus_windows(tok, path: str, n_docs: int, win: int, max_cols: int):
    """Tokenize the first `n_docs` JSONL documents of `path` into `win`-token windows."""
    return text_windows(tok, read_documents(path, n_docs), win, max_cols)


def token_counts(tok, texts, vocab_size: int) -> torch.Tensor:
    """Vocabulary-sized token histogram over raw strings (retain side of alpha)."""
    counts = torch.zeros(vocab_size, dtype=torch.double)
    for text in texts:
        for t in tok(text, add_special_tokens=False).input_ids:
            if t < vocab_size:
                counts[t] += 1
    return counts


def flat_counts(gold_lists, vocab_size: int) -> torch.Tensor:
    """Vocabulary-sized histogram over already-tokenized gold ids (forget side)."""
    flat = torch.tensor([g for gs in gold_lists for g in gs])
    return torch.bincount(flat, minlength=vocab_size).double()
