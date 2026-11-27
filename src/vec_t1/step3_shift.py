"""Step 3: shift towards maturity.

shift_directions finds, for every fine cell type, a direction "towards the most mature 30%".
apply_shift moves the mean of the picked cells of each type to (mean + strength x direction).
Direction = within-type slope (how expression changes as maturity rises) + external maturity axis, half and half.
Size      = length of (mean of the most mature 30% - mean of the type).
"""
from __future__ import annotations
import numpy as np

from .realize import retarget_mean

TAIL = 0.30       # "most mature cells" = top 30% by maturity score
MIN_TYPE = 30     # fewest cells for a fine type to get its own direction (counted in all of E10.5)
MIN_MOVE = 20     # fewest cells for a fine type to be moved (counted among the picked cells)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def tail_minus_mean(A, z, m):
    """Within type (or lineage) mask m: mean of the top 30% by maturity minus the overall mean. Returns a (genes,) vector."""
    return A[m & (z >= np.quantile(z[m], 1 - TAIL))].mean(0) - A[m].mean(0)


def shift_directions(A, z, coarse, fine, external_axes):
    """Directions per fine type (by_type) and, for cells of small types, per lineage (by_lineage).

    A: (cells, genes) full E10.5 expression matrix (log1p CP10K)
    z: (cells,) maturity score; coarse / fine: (cells,) lineage / fine cell type names
    external_axes: {lineage: (genes,) external maturity axis}
    """
    by_lineage = {L: tail_minus_mean(A, z, coarse == L) for L in np.unique(coarse) if (coarse == L).sum() >= MIN_TYPE}
    by_type = {}
    for c in np.unique(fine):
        m = fine == c
        if m.sum() < MIN_TYPE:
            continue
        size = np.linalg.norm(tail_minus_mean(A, z, m))
        zc = z[m] - z[m].mean()
        slope = (A[m] * zc[:, None].astype(np.float32)).mean(0) / (zc.std() + 1e-9)      # expression change as maturity rises
        L = coarse[m][0]
        direction = unit(slope) + (unit(np.asarray(external_axes[L], np.float32)) if L in external_axes else 0.0)
        by_type[c] = (size * unit(direction)).astype(np.float32)
    return by_type, by_lineage


def apply_shift(X0, fine0, coarse0, by_type, by_lineage, alpha):
    """Move the type means of the picked cells X0 (cells, genes) by alpha. Fine types first, the remaining cells per lineage."""
    X = X0.copy()
    done = np.zeros(len(X0), bool)
    for c, v in by_type.items():
        m = fine0 == c
        if m.sum() >= MIN_MOVE:
            X[m] = retarget_mean(X0[m], np.clip(X0[m].mean(0) + alpha * v, 0, None), seed=0)
            done |= m
    for L, v in by_lineage.items():
        m = (coarse0 == L) & ~done
        if m.sum() >= MIN_MOVE:
            X[m] = retarget_mean(X0[m], np.clip(X0[m].mean(0) + alpha * v, 0, None), seed=0)
    return X
