"""Count matrices: loading, normalisation (log1p CP10K), recovering counts, matching depth."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import anndata as ad
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from . import dataio


def lognorm(C) -> np.ndarray:
    C = sp.csr_matrix(C, dtype=np.float64); tot = np.asarray(C.sum(1)).ravel(); tot[tot == 0] = 1
    C = sp.diags(1e4 / tot) @ C; C.data = np.log1p(C.data)
    return np.asarray(C.todense(), np.float32)

def recover_counts(X) -> tuple[sp.csr_matrix, np.ndarray]:
    """log1p-CP10K matrix -> (integer counts, per-cell depth). The smallest non-zero value of a cell is one count."""
    X = sp.csr_matrix(X); X.eliminate_zeros(); E = X.astype(np.float64); E.data = np.expm1(E.data)
    unit = np.minimum.reduceat(E.data, E.indptr[:-1][np.diff(E.indptr) > 0])
    full = np.ones(X.shape[0]); full[np.diff(E.indptr) > 0] = unit
    rows = np.repeat(np.arange(X.shape[0]), np.diff(E.indptr))
    E.data = np.rint(E.data / full[rows])
    return E.tocsr(), np.asarray(E.sum(1)).ravel()

def pooled_rates(C, k: int = 15, n_pc: int = 30, seed: int = 0) -> np.ndarray:
    """Per-cell gene rates from the summed counts of the k nearest cells (in PCA of the log-normalised data)."""
    C = sp.csr_matrix(C, dtype=np.float64); L = lognorm(C)
    Z = PCA(n_components=min(n_pc, L.shape[1] - 1), random_state=seed).fit_transform(L)
    idx = NearestNeighbors(n_neighbors=min(k, L.shape[0])).fit(Z).kneighbors(Z, return_distance=False)
    W = sp.csr_matrix((np.ones(idx.size), (np.repeat(np.arange(idx.shape[0]), idx.shape[1]), idx.ravel())), shape=(idx.shape[0],) * 2)
    P = np.asarray((W @ C).todense()); P /= np.maximum(P.sum(1, keepdims=True), 1)
    return P

def redepth(C, factor: float, rates: np.ndarray | None = None, seed: int = 0) -> sp.csr_matrix:
    """Change every cell's depth by `factor`. Below 1: binomial thinning. Above 1: add Poisson counts drawn from
    the cell's neighbour-pooled rates, so extra counts land on genes that cell's neighbourhood expresses."""
    rng = np.random.default_rng(seed); C = sp.csr_matrix(C, dtype=np.float64)
    if abs(factor - 1) < 1e-9: return C
    if factor < 1:
        out = C.copy(); out.data = rng.binomial(out.data.astype(np.int64), factor).astype(np.float64); out.eliminate_zeros(); return out
    R = pooled_rates(C, seed=seed) if rates is None else rates
    d = np.asarray(C.sum(1)).ravel()
    extra = rng.poisson(R * ((factor - 1) * d)[:, None])
    return sp.csr_matrix(np.asarray(C.todense()) + extra)

def load_counts(rel: str, genes: list[str]) -> ad.AnnData:
    """Stage file restricted to a gene panel, with integer counts in .layers['counts'] and dense log-norm X
    recomputed on that panel (so files with 500 genes used on a 498-gene board stay normalised to 10,000)."""
    a = ad.read_h5ad(dataio.DATA / rel)
    a = a[:, genes].copy()
    C = a.layers["counts"] if "counts" in a.layers else recover_counts(a.X)[0]
    a.layers["counts"] = C.tocsr() if hasattr(C, "tocsr") else __import__("scipy.sparse").sparse.csr_matrix(C)
    a.X = lognorm(a.layers["counts"])
    return a

def med_depth(a) -> float:
    return float(np.median(np.asarray(a.layers["counts"].sum(1)).ravel()))
