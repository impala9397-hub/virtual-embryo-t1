"""Show the value check on the public veckit samples: which ways of writing a mean shift create impossible cells?

Same set-up as public_sample_check.py (direction from half of the 9.5 sample), one split. The shift is also pushed
past the data (alpha 2 and 4) because a forecast that overshoots is exactly when impossible values appear.
The first row checks real 9.5 cells: a useful check must let real later-stage cells pass.
Run:  python demo/value_check_demo.py --samples /path/to/veckit/data
"""
import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vec_t1.realize import retarget_mean
from vec_t1.step4_normalize import renorm
from vec_t1.value_check import check_values


def dense(a):
    return (a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--alpha", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    a = ap.parse_args()
    src = ad.read_h5ad(Path(a.samples) / "sample_8.5.h5ad"); tgt = ad.read_h5ad(Path(a.samples) / "sample_9.5.h5ad")
    Xs, Xt = dense(src), dense(tgt)
    half = np.random.default_rng(0).permutation(Xt.shape[0])[: Xt.shape[0] // 2]
    direction = Xt[half].mean(0) - Xs.mean(0)
    def row(name, alpha, X):
        r = check_values(X, Xs, genes=src.var_names)
        print(f"{name:16s} {alpha:>5s} {r['pred_max']:9.2f} {r['pred_top_share']:10.3f} {r['over_ceiling_cells']:14d} "
              f"{r['over_share_cells']:12d} {r['over_gene_values']:12d}   {'pass' if r['ok'] else 'FAIL'}")

    print(f"reference: the 8.5 sample. limits: value {Xs.max() + 0.5:.2f}, single-gene share {2 * check_values(Xs, Xs)['ref_top_share']:.3f}")
    print(f"{'cells':16s} {'alpha':>5s} {'max value':>9s} {'top share':>10s} {'cells>ceiling':>14s} {'cells>share':>12s} {'gene list':>12s}   verdict")
    row("real 9.5 cells", "", Xt)
    for alpha in a.alpha:
        target = np.clip(Xs.mean(0) + alpha * direction, 0, None)
        row("add", f"{alpha:.0f}", renorm(np.clip(Xs + alpha * direction, 0, None)))
        row("switch, no cap", f"{alpha:.0f}", renorm(retarget_mean(Xs, target, seed=0, cap=False)))
        row("switch, cap", f"{alpha:.0f}", renorm(retarget_mean(Xs, target, seed=0, cap=True)))


if __name__ == "__main__":
    main()
