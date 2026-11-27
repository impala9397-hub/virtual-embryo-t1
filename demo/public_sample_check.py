"""Check on real cells, with the official scorer: how should a mean shift be applied to single cells?

Data    The two 150-cell Task-1 samples that ship with the official scorer (veckit, MIT):
        data/sample_8.5.h5ad (source) and data/sample_9.5.h5ad (target). Nothing from the challenge
        download is used, so anyone can rerun this.
Design  The target cells are split in half. Half A gives a direction (mean of A - mean of source).
        Half B is the held-out truth that predictions are scored against. Every method gets the SAME
        target mean, so the only thing that differs is how the shift is written into the cells:
          copy_last   source cells unchanged (the challenge floor)
          add         add the per-gene shift to every cell, clip at 0 (the usual pseudobulk shift)
          switch      turn genes on/off in real cells until the mean matches (vec_t1.realize.retarget_mean)
        All predictions are renormalised to log1p CP10K before scoring.
Limit   The direction comes from real later-stage cells, so this is NOT a forecast. It isolates the
        realisation step. 150 cells per stage is small; read the spread over splits, not one number.

Run:  python demo/public_sample_check.py --samples /path/to/veckit/data
"""
import argparse
import contextlib
import io
import json
import sys
import tempfile
import warnings
from pathlib import Path

import anndata as ad
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vec_t1.realize import retarget_mean
from vec_t1.step4_normalize import renorm

METRICS = ("de_score", "de_direction", "mmd_u", "variogram")   # the four Task-1 leaderboard metrics


def dense(a):
    return (a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)).astype(np.float32)


def official_score(X, like, target_path, reference_path, tmp):
    """Write the prediction as an .h5ad and score it with veckit, exactly as the CLI would."""
    import veckit
    p = Path(tmp) / "pred.h5ad"
    ad.AnnData(X=X, obs=like.obs.copy(), var=like.var.copy()).write_h5ad(p)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = veckit.score(task="T1", input=p, target=target_path, reference=reference_path)["metrics"]
    return {k: float(m[k]) for k in METRICS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="folder holding sample_8.5.h5ad and sample_9.5.h5ad (veckit/data)")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.5, 1.0], help="fraction of the direction applied")
    ap.add_argument("--out", default=None, help="optional JSON path for the raw numbers")
    a = ap.parse_args()

    src_path = Path(a.samples) / "sample_8.5.h5ad"
    src, tgt = ad.read_h5ad(src_path), ad.read_h5ad(Path(a.samples) / "sample_9.5.h5ad")
    Xs, Xt = dense(src), dense(tgt)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for split in range(a.splits):
            perm = np.random.default_rng(split).permutation(Xt.shape[0])
            half_a, half_b = perm[: len(perm) // 2], perm[len(perm) // 2:]
            truth_path = Path(tmp) / "truth_b.h5ad"
            tgt[half_b].copy().write_h5ad(truth_path)
            direction = Xt[half_a].mean(0) - Xs.mean(0)
            preds = {("copy_last", 0.0): Xs}
            for alpha in a.alpha:
                target_mean = np.clip(Xs.mean(0) + alpha * direction, 0, None)
                preds[("add", alpha)] = renorm(np.clip(Xs + alpha * direction, 0, None))
                preds[("switch", alpha)] = renorm(retarget_mean(Xs, target_mean, seed=split, cap=True))
            for (name, alpha), X in preds.items():
                s = official_score(X, src, truth_path, src_path, tmp)
                s.update(method=name, alpha=alpha, split=split, zero_frac=float((X == 0).mean()),
                         mean_err=float(np.linalg.norm(X.mean(0) - Xt[half_b].mean(0))))
                rows.append(s)
            print(f"split {split + 1}/{a.splits} done", file=sys.stderr)

    truth_zero = float((Xt == 0).mean())
    print(f"\n{a.splits} random splits of the 150 target cells; mean (sd). Lower is better for mmd_u, variogram, mean_err.")
    print(f"zero fraction of the real target cells: {truth_zero:.3f}\n")
    cols = METRICS + ("mean_err", "zero_frac")
    print(f"{'method':10s} {'alpha':>5s} " + " ".join(f"{c:>16s}" for c in cols))
    for key in dict.fromkeys((r["method"], r["alpha"]) for r in rows):
        sel = [r for r in rows if (r["method"], r["alpha"]) == key]
        cells = " ".join(f"{np.mean([r[c] for r in sel]):8.4f} ({np.std([r[c] for r in sel]):.4f})" for c in cols)
        print(f"{key[0]:10s} {key[1]:5.2f} {cells}")
    print("\nswitch minus add, per split (paired):")
    for alpha in a.alpha:
        for c in ("mmd_u", "variogram", "de_score", "de_direction"):
            d = np.array([next(r[c] for r in rows if r["method"] == "switch" and r["alpha"] == alpha and r["split"] == s)
                          - next(r[c] for r in rows if r["method"] == "add" and r["alpha"] == alpha and r["split"] == s)
                          for s in range(a.splits)])
            better = (d < 0).sum() if c in ("mmd_u", "variogram") else (d > 0).sum()
            print(f"  alpha {alpha:.2f}  {c:13s} {d.mean():+.4f}   switch better in {better}/{a.splits} splits")
    if a.out:
        Path(a.out).write_text(json.dumps({"rows": rows, "truth_zero_frac": truth_zero}, indent=1))


if __name__ == "__main__":
    main()
