from dataclasses import dataclass
from typing import List

from util.hparams import HyperParams


@dataclass
class GROMHyperParams(HyperParams):
    # Layers to edit (MLP down_proj = residual writer)
    layers: List[int]
    module: str

    # Closed-form suppression edit
    beta_mlp: float          # suppression strength at the MLP writer
    beta_head: float         # suppression strength at the LM head (if head=True)
    w_r: float               # retain preservation weight
    rho: float               # ridge damping (relative to mean diagonal of G)
    head: bool               # also edit the LM head
    reweight: str            # "specificity" | "none"

    # Key-collection budget
    forget_cols: int
    retain_cols: int

    # Module templates (kept for parity with the other methods in this repo)
    rewrite_module_tmp: str
    layer_module_tmp: str
    mlp_module_tmp: str
    attn_module_tmp: str
    ln_f_module: str
    lm_head_module: str

    model_name: str = ""

    # Generic retain anchor. ZeroUnlearn's utility term uses 1e5 Wikipedia entries;
    # this gives GROM a comparable broad-corpus anchor instead of only in-dataset facts.
    # "answer": keys at answer-token positions (TOFU/corpus setting).
    # "subject_last": one key at the last subject token, as ROME/MEMIT/ZeroUnlearn use on
    # CounterFact. Required here because neighborhood prompts share the relation AND the
    # gold answer with the forget fact, and differ only in the subject.
    key_pos: str = "answer"

    wiki_lines: int = 0
    wiki_path: str = ""
    wiki_maxlen: int = 256

    # Unused by GROM; required only by this harness's post-edit activation dump
    # and its shared covariance plumbing.
    fact_token: str = "subject_last"
    clamp_norm_factor: float = 0.75
    nullspace_threshold: float = 2e-2
    mom2_dataset: str = "wikipedia"
    mom2_n_samples: int = 100000
    mom2_dtype: str = "float32"
    mom2_adjustment: bool = True
    mom2_update_weight: float = 15000.0
