"""Check a prediction .h5ad for values no real cell has, before you upload it.

Run:  python scripts/check_values.py --pred my_prediction.h5ad --ref released_stage.h5ad [more_stages.h5ad ...]
The reference is any file of real cells with the same normalisation (several files are pooled). Genes are matched
by name. Exit code is 1 when something is found, so it can gate a pipeline. No target data is needed.
"""
import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vec_t1.value_check import check_values, format_report


def dense(a):
    return (a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ref", required=True, nargs="+")
    ap.add_argument("--json", default=None, help="optional path for the full report")
    a = ap.parse_args()
    pred = ad.read_h5ad(a.pred)
    refs = [ad.read_h5ad(p) for p in a.ref]
    genes = [g for g in pred.var_names if all(g in r.var_names for r in refs)]
    if len(genes) < pred.n_vars:
        print(f"note: {pred.n_vars - len(genes)} prediction genes are missing from the reference and are skipped")
    ref = np.vstack([dense(r[:, genes]) for r in refs])
    rep = check_values(dense(pred[:, genes]), ref, genes=genes)
    print(format_report(rep))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=1))
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
