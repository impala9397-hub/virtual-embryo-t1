"""Run: uv run python -m pytest -q   (synthetic data only, a few seconds)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vec_t1.realize import retarget_mean


def sparse_cells(seed=0, n=300, g=60, depth=80):
    rng = np.random.default_rng(seed)
    rate = np.exp(rng.normal(0, 1.2, g) + rng.normal(0, 0.5, (n, g)))
    counts = rng.poisson(depth * rate / rate.sum(1, keepdims=True))
    return np.log1p(counts / np.maximum(counts.sum(1, keepdims=True), 1) * 1e4).astype(np.float32)


def test_mean_reaches_target_and_input_is_untouched():
    X = sparse_cells(); before = X.copy()
    target = np.clip(X.mean(0) + np.random.default_rng(1).normal(0, 0.2, X.shape[1]), 0, None)
    Y = retarget_mean(X, target, seed=0, cap=True)
    assert np.array_equal(X, before)
    assert np.abs(Y.mean(0) - target).max() < 0.05
    assert Y.min() >= 0


def test_sparsity_is_kept_where_adding_destroys_it():
    X = sparse_cells()
    shift = np.random.default_rng(2).normal(0, 0.2, X.shape[1])
    target = np.clip(X.mean(0) + shift, 0, None)
    switched = retarget_mean(X, target, seed=0, cap=True)
    added = np.clip(X + shift, 0, None)
    zero = lambda M: float((M == 0).mean())
    assert abs(zero(switched) - zero(X)) < 0.10
    assert abs(zero(added) - zero(X)) > 0.20


def test_cap_stops_values_no_real_cell_has():
    """Five cells express a gene; the target mean needs more than the whole population can give."""
    X = sparse_cells(n=200)
    X[:, 0] = 0.0; X[:5, 0] = 1.0
    target = X.mean(0).copy(); target[0] = 3.0
    free = retarget_mean(X, target, seed=0)
    capped = retarget_mean(X, target, seed=0, cap=True)
    assert free[:, 0].max() > 50          # the shortfall lands on five cells
    assert capped[:, 0].max() <= 1.0      # never above the largest value seen for that gene


def test_same_seed_same_output():
    X = sparse_cells(); target = X.mean(0) * 1.2
    assert np.array_equal(retarget_mean(X, target, seed=3, cap=True), retarget_mean(X, target, seed=3, cap=True))
