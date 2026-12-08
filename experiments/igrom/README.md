# I-GROM: interval extension of GROM, experiments

Code and results for the interval-unlearning (I-GROM) experiments on top of the GROM repo.
All paths below are relative to the repository root; run the scripts from there.
Summary of findings: `notebooks/wyniki_tofu.ipynb` and `results/wnioski/wnioski_spotkanie.pdf` (both in Polish).

## Setup

```bash
pip install -r requirements.txt   # + jupyter to open the notebooks
```

Changes to the original GROM files (`grom/data.py`, `solver.py`, `edit.py`, `targets.py`)
are compatibility fixes only: transformers 5 `apply_chat_template`, and Apple MPS (no float64).
All LLM scripts default to `--device mps`; pass `--device cuda` on a GPU machine. The model
(`open-unlearning/tofu_Llama-3.2-1B-Instruct_full`, which also provides the tokenizer) and the
TOFU data are downloaded from the HF Hub on first use.

## Code

| file | what |
|---|---|
| `grom/interval.py` | I-GROM update (closed form, Cholesky), interval target, single-rounding write |
| `grom/radii.py` | weight radii: bf16, int-b absmax (per row / group), NF4, quantizer + bf16 store |
| `grom/certify.py` | exact certificates: target-shift interval (Lemma 3), head argmax (Lemma 4) |
| `tests/test_igrom.py` | 10 checks, `python tests/test_igrom.py` |

## Experiments (in order)

| script | output | runtime (M-series Mac) |
|---|---|---|
| `experiments/igrom/igrom_moons.py` | toy make_moons: GROM vs I-GROM, certificates, attacks -> `results/igrom_moons/` | minutes |
| `experiments/igrom/igrom_moons_ext.py` | toy: non-uniform radii, margin target | minutes |
| `experiments/igrom/igrom_viz_data.py` | data for `notebooks/igrom_viz.ipynb` | seconds |
| `experiments/igrom/kappa_llama.py` | spread of kappa_j on the LLaMA head -> `results/kappa_llama.json` | ~5 min |
| `experiments/igrom/tofu_head_eval.py` | head-only GROM vs I-GROM on TOFU, certificates, real quantization -> `results/tofu_head_eval*.json` | ~10 min (+ hidden-state cache 1 GB on first run) |
| `experiments/igrom/tofu_head_margin.py` | margin target on the head -> `results/tofu_head_margin.json` | ~10 min (needs the cache above) |
| `experiments/igrom/tofu_layer_beta.py --stage search` | per-layer beta, full GROM (layers 11-15), parallel approx. -> `results/tofu_layer_beta/search.json` | ~1.5 h (+ unit updates 336 MB on first run) |
| `experiments/igrom/tofu_layer_beta.py --stage search --configs results/tofu_layer_beta/designed_configs.json --out designed.json` | designed allocations | ~15 min |
| `experiments/igrom/tofu_layer_beta.py --stage verify --configs results/tofu_layer_beta/verify_configs.json` | true sequential GROM | ~25 min per config |
| `experiments/igrom/wnioski_figs.py` | figures 4 and 6 of the meeting notes | seconds |

LLM scripts: run with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1` once model and data are cached.

## Results included

All small result files (JSON, figures) are included, so both notebooks run without
recomputing anything. The two caches (`results/tofu_head_cache.pt`,
`results/tofu_layer_beta/unit_updates.pt`) are not included; the scripts rebuild them.
