"""Step 2, part 2: per-cell sampling probability and the draw itself.

Probability = target lineage proportion x a mild preference for mature cells. Cells are drawn without
replacement by systematic sampling, so cell types and maturity levels are covered evenly."""
from __future__ import annotations
import numpy as np
import pandas as pd

from . import lineage


def compute_cell_weights(
    adata_base: ad.AnnData,
    target_lineage_fractions: dict[str, float],
    z_mat: np.ndarray | None = None,
    beta_mat: float = 0.0,
    beta_depth: float = 0.0,
    max_within_ratio: float = 3.0,
    fine_subtype_mult: dict[str, float] | None = None,
) -> np.ndarray:
    """Combine lineage-level target fractions with within-lineage maturity (`beta_mat * z_mat`),
    within-lineage UMI depth preference (`beta_depth * z_depth`), and optional fine-subtype priors.
    """
    cts = adata_base.obs["celltype"].astype(str).values
    coarse = lineage.coarse(cts)
    d_umi = np.asarray(adata_base.layers["counts"].sum(1)).ravel().astype(np.float64)
    log_umi = np.log1p(d_umi)

    N = adata_base.n_obs
    w = np.zeros(N, dtype=np.float64)
    have = set(coarse)
    tot_f = sum(v for k, v in target_lineage_fractions.items() if k in have)
    if tot_f <= 0:
        return np.full(N, 1.0 / N, dtype=np.float64)

    log_cap = float(np.log(max(max_within_ratio, 1.0001)))
    for L, frac in target_lineage_fractions.items():
        if L not in have or frac <= 0:
            continue
        idx = np.where(coarse == L)[0]
        w_L = frac / tot_f
        logits = np.zeros(len(idx), dtype=np.float64)

        if z_mat is not None and abs(beta_mat) > 1e-8:
            logits += beta_mat * z_mat[idx]

        if abs(beta_depth) > 1e-8 and len(idx) >= 10:
            lu = log_umi[idx]
            sd_u = float(np.std(lu))
            if sd_u > 1e-8:
                logits += beta_depth * ((lu - lu.mean()) / sd_u)

        logits = np.clip(logits, -log_cap, log_cap)
        p = np.exp(logits - logits.max())

        if fine_subtype_mult:
            sub_m = np.array([fine_subtype_mult.get(c, 1.0) for c in cts[idx]], dtype=np.float64)
            p *= sub_m

        p /= p.sum()
        w[idx] = w_L * p

    w /= w.sum()
    return w

def waterfill_inclusion_probs(weights: np.ndarray, n: int) -> np.ndarray:
    """Convert non-negative weights `w` of length M >= n into exact without-replacement
    inclusion probabilities `pi` in [0, 1]^M with `sum(pi) == n`, via water-filling cap at 1.0.
    """
    w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    M = len(w)
    if n >= M:
        return np.ones(M, dtype=np.float64)
    if w.sum() <= 0:
        return np.full(M, n / M, dtype=np.float64)
    w = w / w.sum()
    if w.max() * n <= 1.0 + 1e-12:
        return np.minimum(w * n, 1.0)

    lo, hi = 1.0, float(n) / max(float(np.sort(w)[-n]), 1e-15)
    while np.minimum(hi * w, 1.0).sum() < n:
        hi *= 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if np.minimum(mid * w, 1.0).sum() < n:
            lo = mid
        else:
            hi = mid
    pi = np.minimum(0.5 * (lo + hi) * w, 1.0)
    return pi

def sample_pt_lhs(
    weights: np.ndarray,
    n: int,
    coarse_labels: np.ndarray,
    fine_labels: np.ndarray | None = None,
    order_score: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Duplicate-free stratified Latin-hypercube / systematic PPSWOR sampling (`pt_lhs`):
    1. Caps inclusion probabilities `pi_i <= 1.0` with `sum(pi) = n` -> GUARANTEES ZERO DUPLICATE CELLS
       (preventing off-diagonal `Kaa=1` inflation in `mmd_unbiased`).
    2. Orders cells by `(coarse_lineage, fine_celltype, order_score)` and applies systematic LHS
       sampling on cumulative `pi`, preserving exact lineage/subtype shares and evenly tiling
       the within-type maturity distribution.
    """
    rng = np.random.default_rng(seed)
    M = len(weights)
    if n >= M:
        return np.arange(M, dtype=np.int64)

    pi = waterfill_inclusion_probs(weights, n)
    fine = coarse_labels if fine_labels is None else fine_labels
    sc = rng.random(M) if order_score is None else (np.asarray(order_score, np.float64) + 1e-7 * rng.random(M))

    # Lexicographic sort: coarse_lineage -> fine_celltype -> maturity score
    # Use random permutation of lineage order across seeds so boundary rounding is unbiased
    u_coarse = list(np.unique(coarse_labels))
    rng.shuffle(u_coarse)
    coarse_rank = np.zeros(M, dtype=np.int32)
    for r_idx, c_name in enumerate(u_coarse):
        coarse_rank[coarse_labels == c_name] = r_idx

    u_fine = list(np.unique(fine))
    rng.shuffle(u_fine)
    fine_rank = np.zeros(M, dtype=np.int32)
    for r_idx, f_name in enumerate(u_fine):
        fine_rank[fine == f_name] = r_idx

    perm = np.lexsort((sc, fine_rank, coarse_rank))
    pi_sorted = pi[perm]
    cdf = np.cumsum(pi_sorted)
    # Rescale exact total to n for numerical precision
    cdf *= (n / cdf[-1])

    u0 = rng.random()
    grid = u0 + np.arange(n, dtype=np.float64)
    chosen_pos = np.searchsorted(cdf, np.minimum(grid, n - 1e-11), side="right")
    chosen_pos = np.clip(chosen_pos, 0, M - 1)

    # Safety: ensure strict uniqueness even under extreme floating-point ties
    if len(np.unique(chosen_pos)) < n:
        used = set()
        fixed = []
        for pos in chosen_pos:
            p = int(pos)
            if p not in used:
                used.add(p)
                fixed.append(p)
            else:
                # step to nearest unused neighbor in sorted order
                for delta in range(1, M):
                    if p + delta < M and (p + delta) not in used:
                        used.add(p + delta)
                        fixed.append(p + delta)
                        break
                    if p - delta >= 0 and (p - delta) not in used:
                        used.add(p - delta)
                        fixed.append(p - delta)
                        break
        chosen_pos = np.array(fixed, dtype=np.int64)

    return np.sort(perm[chosen_pos])
