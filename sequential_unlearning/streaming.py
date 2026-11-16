"""Exact streaming GROM: absorb deletion requests into constant-size statistics.

The GROM edit of a layer (Theorem 1) depends on the forget data only through sums
over forget positions. With keys collected on the original model ("parallel keys"),
everything the solve needs after requests 1..t is a running sum:

    C_f    += K_f K_f^T                        key covariance           (n x n)
    M[v]   += sum of keys whose gold token = v  per-token key sums       (T x n)
    c_f[v] += count of gold token v             forget token counts      (V)
    s      += number of forget positions

plus the fixed retain covariance C_r over r retain positions. At any point in the
stream the edit of the union of all requests so far is recovered exactly:

    alpha  = specificity weight from c_f and the retain counts
    B      = -(beta / s) * sum_v alpha[v] * uhat[v] M[v]^T        (suppress target)
    G      = (w_r / r) C_r + C_f / s + mu I,    mu = rho * tr(.) / n
    P      = B G^{-1}

The raw text of a request can be discarded once it is absorbed: the provider keeps
only these statistics, whose size does not grow with the number of requests, and the
model after request t is identical (to float64 round-off) to the batch edit on the
union of requests 1..t, whatever their order. The target is linear in the strength,
so the solve is done once at unit strength and rescaled.

The `rmu` target (WMDP) needs only the per-layer key sum in place of M:
B = (c / s) * u (sum_j k_j)^T for the fixed random direction u.
"""
from typing import Callable, Dict, List, Optional, Sequence

import torch

from grom.targets import corruption_direction, specificity_alpha, unit_unembeddings


@torch.no_grad()
def collect_keys(model, tok, ids_list: List[List[int]], lp_list: List[int],
                 modules: Dict[int, torch.nn.Module], device: str,
                 fn: Callable[[int, torch.Tensor, Optional[torch.Tensor]], None],
                 golds: Optional[List[List[int]]] = None, bs: int = 16) -> None:
    """One forward pass that feeds the keys of every edited layer to `fn`.

    For every batch and layer, `fn(layer, K, g)` receives the keys K (positions x n,
    float32) at the answer-predicting positions and, when `golds` is given, the gold
    next token of each position. Same positions as `grom.keys.forward_collect`.
    """
    captured = {}
    hooks = []
    for layer, module in modules.items():
        def hook(m, inp, layer=layer):
            captured[layer] = inp[0]
        hooks.append(module.register_forward_pre_hook(hook))

    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    try:
        for i in range(0, len(ids_list), bs):
            chunk, lps = ids_list[i:i + bs], lp_list[i:i + bs]
            width = max(len(x) for x in chunk)
            inp = torch.full((len(chunk), width), pad, dtype=torch.long)
            att = torch.zeros((len(chunk), width), dtype=torch.long)
            for j, ids in enumerate(chunk):
                inp[j, :len(ids)] = torch.tensor(ids)
                att[j, :len(ids)] = 1
            model.model(input_ids=inp.to(device), attention_mask=att.to(device))

            positions = [list(range(lps[j] - 1, len(ids) - 1)) or [len(ids) - 1]
                         for j, ids in enumerate(chunk)]
            g = None
            if golds is not None:
                g = torch.tensor([t for gs in golds[i:i + bs] for t in gs],
                                 dtype=torch.long, device=device)
            for layer in modules:
                src = captured[layer]
                K = torch.cat([src[j, pos, :] for j, pos in enumerate(positions)], 0).float()
                fn(layer, K, g)
    finally:
        for h in hooks:
            h.remove()


def solve_from_moments(Cf: torch.Tensor, s: int, Cr: torch.Tensor, r: int,
                       B: torch.Tensor, w_r: float, rho: float) -> torch.Tensor:
    """P = B G^{-1} with G = (w_r/r) Cr + Cf/s + mu I -- the GROM closed form written
    in terms of key covariances (see `grom.solver` for the same solve from raw keys)."""
    n = Cf.shape[0]
    G = w_r * Cr / r + Cf / s
    mu = rho * (G.diagonal().sum() / n).item()
    G = G + mu * torch.eye(n, dtype=G.dtype, device=G.device)
    return torch.linalg.solve(G, B.T).T


class GROMStream:
    """Sufficient statistics of a GROM edit, updated one deletion request at a time.

        stream = GROMStream(model, layers=[11, 12, 13, 14, 15], w_r=100, rho=0.03)
        stream.add_retain(tok, retain_ids, retain_lens, retain_counts)
        for request in requests:
            stream.absorb(tok, *request)          # raw request can now be discarded
            P = stream.solve()                    # edit of the union, unit strength
            stream.apply(P, strength=65)          # ... serve / evaluate ...
            stream.reset()                        # back to the original weights

    Keys are always collected on the original weights, so call `reset()` before the
    next `absorb()`.
    """

    def __init__(self, model, layers: Sequence[int], w_r: float, rho: float,
                 target: str = "suppress", seed: int = 0, device: str = "cuda",
                 stats_device: Optional[str] = None, batch_size: int = 16):
        if target not in ("suppress", "rmu"):
            raise ValueError(f"unknown target {target!r}")
        self.model, self.layers = model, list(layers)
        self.w_r, self.rho, self.target = w_r, rho, target
        self.device = device
        self.stats_device = stats_device or device
        self.batch_size = batch_size

        self.modules = {L: model.model.layers[L].mlp.down_proj for L in self.layers}
        self.W0 = {L: m.weight.detach().clone() for L, m in self.modules.items()}
        d_out, n = self.modules[self.layers[0]].weight.shape
        self.n = n
        vocab_size = model.lm_head.weight.shape[0]
        zeros = lambda *shape: torch.zeros(*shape, dtype=torch.float64,
                                           device=self.stats_device)

        # retain side: fixed once
        self.Cr = {L: zeros(n, n) for L in self.layers}
        self.r = 0
        self.retain_counts = None

        # forget side: running sums over requests
        self.Cf = {L: zeros(n, n) for L in self.layers}
        self.s = 0
        self.n_requests = 0
        if target == "suppress":
            self.uhat = unit_unembeddings(model).to(device)
            self.token_row: Dict[int, int] = {}          # gold token id -> row of M
            self.M = {L: zeros(0, n) for L in self.layers}
            self.forget_counts = torch.zeros(vocab_size, dtype=torch.float64, device=device)
        else:
            self.u = corruption_direction(d_out, seed, device)
            self.key_sum = {L: zeros(n) for L in self.layers}

    # -- statistics -------------------------------------------------------------------
    def add_retain(self, tok, ids_list, lp_list, retain_counts: Optional[torch.Tensor]):
        """Accumulate the retain covariance (once, before the first request)."""
        def acc(L, K, g):
            Kd = K.double()
            self.Cr[L] += (Kd.T @ Kd).to(self.stats_device)
            if L == self.layers[0]:
                self.r += K.shape[0]
        collect_keys(self.model, tok, ids_list, lp_list, self.modules, self.device, acc,
                     bs=self.batch_size)
        self.retain_counts = retain_counts

    def absorb(self, tok, ids_list, lp_list, gold_list) -> int:
        """Fold one deletion request into the statistics; returns its key count."""
        before = self.s

        def acc(L, K, g):
            Kd = K.double()
            self.Cf[L] += (Kd.T @ Kd).to(self.stats_device)
            if self.target == "suppress":
                rows = torch.tensor([self.token_row.setdefault(int(v), len(self.token_row))
                                     for v in g.tolist()], dtype=torch.long,
                                    device=self.stats_device)
                grow = len(self.token_row) - self.M[L].shape[0]
                if grow > 0:
                    self.M[L] = torch.cat([self.M[L], torch.zeros(
                        grow, self.n, dtype=torch.float64, device=self.stats_device)], 0)
                self.M[L].index_add_(0, rows, Kd.to(self.stats_device))
            else:
                self.key_sum[L] += Kd.sum(0).to(self.stats_device)
            if L == self.layers[0]:
                self.s += K.shape[0]
                if self.target == "suppress":
                    self.forget_counts.index_add_(
                        0, g, torch.ones(g.numel(), dtype=torch.float64, device=self.device))

        collect_keys(self.model, tok, ids_list, lp_list, self.modules, self.device, acc,
                     golds=gold_list if self.target == "suppress" else None,
                     bs=self.batch_size)
        self.n_requests += 1
        return self.s - before

    # -- solve ------------------------------------------------------------------------
    @torch.no_grad()
    def solve(self) -> Dict[int, torch.Tensor]:
        """Unit-strength edit P(1) of the union of all requests so far, per layer."""
        if self.s == 0 or self.r == 0:
            raise RuntimeError("absorb the retain set and at least one request first")
        s = self.s
        if self.target == "suppress":
            alpha = specificity_alpha(self.forget_counts, self.retain_counts.to(self.device))
            tokens = torch.tensor(sorted(self.token_row, key=self.token_row.get),
                                  dtype=torch.long, device=self.device)
            weighted = (self.uhat[tokens].double() * alpha[tokens].unsqueeze(1)).T  # (d, T)
        P = {}
        for L in self.layers:          # one layer on the compute device at a time
            if self.target == "suppress":
                B = -(1.0 / s) * weighted @ self.M[L].to(self.device)
            else:
                B = (1.0 / s) * torch.outer(self.u, self.key_sum[L].to(self.device))
            P[L] = solve_from_moments(self.Cf[L].to(self.device), s,
                                      self.Cr[L].to(self.device), self.r, B,
                                      self.w_r, self.rho)
            del B
        return P

    @staticmethod
    def norm(P: Dict[int, torch.Tensor]) -> float:
        """Frobenius norm of the whole multi-layer edit."""
        return sum(float(p.norm()) ** 2 for p in P.values()) ** 0.5

    # -- weights ----------------------------------------------------------------------
    @torch.no_grad()
    def apply(self, P: Dict[int, torch.Tensor], strength: float) -> None:
        for L, m in self.modules.items():
            m.weight.data = (self.W0[L].double() + strength * P[L]).to(self.W0[L].dtype)

    @torch.no_grad()
    def reset(self) -> None:
        for L, m in self.modules.items():
            m.weight.data = self.W0[L].clone()
