"""Move a population mean to a target by switching genes on and off in real cells (no value is added to every cell)."""
from __future__ import annotations
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def knn_smooth(X: np.ndarray, k: int = 15, n_pc: int = 30, seed: int = 0) -> np.ndarray:
    Z = PCA(n_components=min(n_pc, X.shape[1] - 1, X.shape[0] - 1), random_state=seed).fit_transform(X)
    idx = NearestNeighbors(n_neighbors=min(k, X.shape[0])).fit(Z).kneighbors(Z, return_distance=False)
    out = np.zeros_like(X)
    for j in range(idx.shape[1]):
        out += X[idx[:, j]]
    return out / idx.shape[1]

def retarget_mean(X: np.ndarray, target_mean: np.ndarray, smooth: np.ndarray | None = None, seed: int = 0,
                  min_delta: float = 0.0, donor: np.ndarray | None = None, cap: bool = False) -> np.ndarray:
    """Return a copy of X (cells x genes, log1p) whose column means equal target_mean as closely as on/off
    switching allows. `donor` (cells x genes) supplies realistic non-zero values for genes that X never expresses.

    cap=True is recommended for new work: when every cell is already on and the mean is still short, the
    remainder is added to the expressing cells but never above the largest value seen for that gene. Without
    it, a target the population cannot reach is forced onto a few cells and produces values no real cell has
    (see README, "Pitfall"). The default stays False so the c7 file is reproduced bit for bit."""
    rng = np.random.default_rng(seed)
    X = X.copy(); n = X.shape[0]
    S = knn_smooth(X, seed=seed) if smooth is None else smooth
    cur = X.mean(0); delta = np.asarray(target_mean, np.float64) - cur
    for g in np.where(np.abs(delta) > max(min_delta, 1e-6))[0]:
        col = X[:, g]; nz = col > 0
        if delta[g] < 0:                                   # switch off the least-supported expressing cells
            if not nz.any(): continue
            need = -delta[g] * n
            cand = np.where(nz)[0]
            order = cand[np.argsort(S[cand, g] + 1e-6 * rng.random(len(cand)))]
            csum = np.cumsum(col[order])
            k = int(np.searchsorted(csum, need))
            col[order[:k]] = 0.0
            if k < len(order):                             # shave the remainder off the next cell
                rest = need - (csum[k - 1] if k > 0 else 0.0)
                col[order[k]] = max(col[order[k]] - rest, 0.0)
        else:                                              # switch on the best-supported silent cells
            pool = col[nz] if nz.sum() >= 5 else (donor[:, g][donor[:, g] > 0] if donor is not None else np.array([]))
            if len(pool) == 0: continue
            top = max(float(pool.max()), float(col.max())) if cap else np.inf
            need = delta[g] * n
            cand = np.where(~nz)[0]
            if len(cand) == 0:
                X[:, g] = np.minimum(col + delta[g], top); continue
            order = cand[np.argsort(-(S[cand, g] + 1e-6 * rng.random(len(cand))))]
            vals = rng.choice(pool, size=len(order), replace=True)
            csum = np.cumsum(vals)
            k = int(np.searchsorted(csum, need)) + 1
            k = min(k, len(order))
            col[order[:k]] = vals[:k]
            short = need - csum[k - 1]
            if short > 0 and nz.any():                     # every cell already on: scale expressing cells up
                col[nz] = np.minimum(col[nz] + short / nz.sum(), top)
        X[:, g] = col
    return X.astype(np.float32)
