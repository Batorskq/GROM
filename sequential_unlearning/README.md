# Sequential unlearning

In deployment, deletion requests arrive one at a time: one author asks to be removed
today, a book is taken down next week. Chaining unlearning runs, so that each new
request edits the previous model, makes gradient methods lose utility from one request
to the next. Re-running them from scratch on all requests so far avoids that, but it
needs the raw text of every past request and a full training run per request.

GROM has a native streaming mode. Its closed form depends on the forget data only
through **running sums**, so each request is folded into a set of statistics of
constant size, its raw text is discarded, and the exact edit for *all requests so far*
is re-solved in seconds. The model after request *k* is the GROM edit of requests
1..*k* applied to the original weights, whatever order the requests came in, so
utility has nothing to drift from.

```
sequential_unlearning/
├── streaming.py     GROMStream: the sufficient statistics and the exact solve
└── run_stream.py    split a benchmark's forget set into requests and process them one by one
```

## How it works

Keys are collected on the original model. For each edited layer, the statistics after
requests 1..*t* are

```
C_f    += K_f K_f^T                         key covariance                (n x n)
M[v]   += sum of keys whose gold token is v  per-token key sums            (T x n)
c_f[v] += count of gold token v              for the specificity weight    (V)
s      += number of forget positions
```

together with the retain covariance `C_r`, which is computed once. These are all the
closed form (Theorem 1) needs:

```
alpha = specificity weight from c_f and the retain token counts
B     = -(beta / s) * sum_v alpha[v] * uhat[v] M[v]^T
P     = B ( (w_r/r) C_r + C_f/s + mu I )^-1
W     = W_0 + P
```

Their size does not grow with the number of requests. The resulting edit matches the
batch edit on the union of the requests up to float64 round-off and is independent of
their order; [`tests/test_streaming.py`](../tests/test_streaming.py) checks both
properties. Absorbing a request and re-solving takes about 3 s on the 1B TOFU model and
10 s on the 7B MUSE-Books model.

## Run

Both benchmarks use the same configs as [`run_grom.py`](../run_grom.py). The forget
set is split, in order, into `--requests` contiguous requests.

```bash
# TOFU-10%: 20 requests, one fictitious author (20 QA pairs) each
python sequential_unlearning/run_stream.py configs/tofu10.yaml --requests 20 \
    --norm_budget 32.06 --out checkpoints/tofu10_stream

# MUSE-Books: 4 requests, one Harry Potter book each
python sequential_unlearning/run_stream.py configs/muse_books.yaml --requests 4 \
    --strength 500 --out checkpoints/muse_books_stream
```

Every request appends a line to `<out>/stream.jsonl` with its size, the strength
used, the norm of the edit, and the absorb and solve times. `--save` chooses which
per-request checkpoints are written (`last` by default; `all` writes
`request_01/ … request_k/`).

To score the model after every request, add `--evaluate`. This runs the
OpenUnlearning evaluator in-process, so no checkpoint is needed. Set it up as described
in [`relearning_attacks/README.md`](../relearning_attacks/README.md#setup):

```bash
python sequential_unlearning/run_stream.py configs/tofu10.yaml --requests 20 \
    --norm_budget 32.06 --save none --evaluate --out results/tofu10_stream
```

On TOFU the forgetting score F after request *k* is measured on the authors requested
so far; `F_other` gives the same score on the authors not yet requested.

The statistics are dominated by two `n x n` float64 covariances per edited layer, about
8 GB for the four layers edited in the 7B MUSE models. If they do not fit on the GPU
next to the model, `--stats_device cpu` keeps them in host memory.

### Edit strength

A config's strength was tuned for the whole forget set. Applied unchanged to a single
request, it produces a much larger edit; on TOFU the edit is about 3× larger, which
costs utility at the first requests. Since `P` is linear in the strength, a
per-request strength costs no extra solve:

* `--norm_budget B` sets the strength of every request so that the Frobenius norm of
  the edit (over all edited layers) equals `B`, the norm of the full-set edit. For
  TOFU-10% this is 32.06, which gives β = 23, 28, 32, … rising to the config's β = 65
  at the last request.
* `--strength c` keeps a fixed strength. On MUSE-Books `c = 500` works better in the
  streaming setting than the batch config's 350.

## Results

**TOFU-10%** (Llama-3.2-1B-Instruct), 20 one-author requests. Final = (MU + F)/2, where
F is the forgetting of the authors requested so far. A model retrained without the
whole forget set scores 0.70.

| request *k* | 1 | 5 | 10 | 20 |
|---|---|---|---|---|
| **GROM** (streaming), Final | **0.76** | **0.75** | **0.74** | **0.72** |
| ↳ model utility MU | 0.596 | 0.594 | 0.596 | 0.587 |
| ↳ forgetting F | 0.917 | 0.903 | 0.881 | 0.860 |
| NPO (chained), Final | 0.69 | 0.66 | 0.57 | 0.51 |
| SimNPO (chained), Final | 0.67 | 0.64 | 0.63 | 0.58 |

Utility stays at the level of the retrained model (MU 0.591) for all 20 requests. The
chained fine-tuning baselines lose a little at every request.

**MUSE-Books** (ICLM-7B), one book per request. MUSE aggregate score (↑); the model
before unlearning scores 47.8.

| request | book 1 | book 2 | book 3 | book 4 |
|---|---|---|---|---|
| **GROM** (streaming) | **63.0** | **65.4** | **69.5** | **68.6** |
| NPO (chained) | 47.6 | 47.8 | 49.2 | 51.5 |
| SimNPO (chained) | 49.6 | 49.6 | 57.6 | 60.1 |

GROM removes verbatim memorization at every request (VerbMem 6.6–9.1). Chained NPO
and SimNPO leave the first two books in place (VerbMem ≥ 98.5).

NPO and SimNPO fine-tune the previous checkpoint on each new request with the
OpenUnlearning leaderboard hyperparameters; their code is not part of this repository.

### Notes

* The statistics are second moments of hidden states computed from the deleted data.
  The accurate claim is that *no raw request data is retained*, not that no
  information about it is.
* Collecting all keys on the original model is what makes the solve exact for any
  order. It differs slightly from the batch recipe of `run_grom.py`, which re-collects
  keys after each edited layer. The difference costs about 0.03 Final on TOFU-10% at
  the end of the stream (0.72 vs 0.75).
* The retain statistics use every retain position. The batch edit subsamples 40k of
  them.
