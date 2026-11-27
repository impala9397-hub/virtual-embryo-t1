"""The whole flow that builds the Task 1 c7 file. The details of each step are in step*.py.

  0. load data          challenge data E8.5, E9.5, E10.5 (single-cell RNA, heart region)
  1. maturity score     step1_maturity
  2. pick cells         step2_composition (target lineage proportions) + step2_sampling (probability, draw)
  3. shift to maturity  step3_shift
  4. renormalise        step4_normalize
"""
from __future__ import annotations
import numpy as np

from . import counts, dataio, lineage
from . import step1_maturity, step2_composition, step2_sampling, step3_shift, step4_normalize

BOARD = "T1:test"
N_CELLS = 4200     # number of cells to pick
ALPHA = 0.75       # shift strength


def build_c7(alpha: float = ALPHA):
    """Returns (X, genes). X: (4,200 cells, 32,285 genes) log1p CP10K matrix."""
    # 0. load data
    genes = dataio.panel(BOARD)
    a85 = counts.load_counts("T1/E8.5_RNA.h5ad", genes)
    a95 = counts.load_counts("T1/E9.5_RNA.h5ad", genes)
    a105 = counts.load_counts("val/T1/E10.5_RNA.h5ad", genes)          # the cells we build from
    fine = a105.obs["celltype"].astype(str).values
    coarse = np.asarray(lineage.coarse(fine)).astype(str)

    # 1. maturity score: external maturity axis 80% + E9.5 -> E10.5 progress 20%, standardised per lineage
    axes = step1_maturity.build_concordant_external_axes(genes=genes, base_X=a105.X, base_coarse=coarse, ref_depth=counts.med_depth(a105),
                                                         qiu_early=(9.0, 9.5), allow_feng_early=True, seed=0)
    z = 0.80 * step1_maturity.score_within_lineage_maturity_ext(a105, genes, axes, by_fine_celltype=False) \
        + 0.20 * step1_maturity.score_within_lineage_pseudotime_int(a95, a105, seed=0)
    for L in np.unique(coarse):
        m = coarse == L
        if m.sum() >= 15 and np.std(z[m]) > 1e-8:
            z[m] = (z[m] - z[m].mean()) / np.std(z[m])

    # 2. pick cells: target lineage proportions -> per-cell probability (no preference for deeply sequenced cells) -> draw without replacement
    fracs = [lineage.fractions(a.obs["celltype"].astype(str).values) for a in (a85, a95, a105)]
    target = step2_composition.comp_morphogenetic_feulner_coda(a105, genes, fracs, lam_feulner=0.68, rho_prog=0.38, collar_floor=0.025,
                                                               rho_collar=0.65, surge_scale=0.75, blood_high_damp=0.30)
    w = step2_sampling.compute_cell_weights(a105, target, z_mat=z, beta_mat=0.80, beta_depth=0.0, max_within_ratio=4.0)
    idx = step2_sampling.sample_pt_lhs(w, N_CELLS, coarse, fine, order_score=z, seed=0)
    assert len(np.unique(idx)) == N_CELLS

    # 3. shift towards maturity
    A = np.asarray(a105.X.todense() if hasattr(a105.X, "todense") else a105.X, np.float32)
    by_type, by_lineage = step3_shift.shift_directions(A, z, coarse, fine, axes["lineage_mat_axes"])
    X = step3_shift.apply_shift(A[idx].copy(), fine[idx], coarse[idx], by_type, by_lineage, alpha)

    # 4. renormalise
    return step4_normalize.renorm(X), genes
