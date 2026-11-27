"""Find values in predicted cells that no real cell has.

A prediction can match the population mean and still contain single cells that are biologically impossible,
for example one gene holding most of a cell's counts. Format validators pass such a file (the values are finite
and non-negative), and mean-based metrics hide it.

Two checks give the verdict. Both are calibrated on a reference of real cells with the same normalisation
(for example the released stage you predict from); no target data is used.
  ceiling     a value above the largest value of ANY gene in the reference, plus a margin
  top share   one gene takes a larger share of a cell's total than in any reference cell, times a factor
A per-gene comparison is reported as a list to look at, not as a verdict: real later-stage cells also exceed
the per-gene maximum of an earlier stage (see README), so that alone does not prove a value is impossible.
"""
from __future__ import annotations
import numpy as np


def _top_share(X: np.ndarray) -> np.ndarray:
    lin = np.expm1(X.astype(np.float64))
    tot = lin.sum(1)
    return np.divide(lin.max(1), tot, out=np.zeros_like(tot), where=tot > 0)


def check_values(pred: np.ndarray, ref: np.ndarray, genes=None, ceiling_margin: float = 0.5,
                 share_factor: float = 2.0, gene_margin: float = 2.0, top: int = 10) -> dict:
    """Compare predicted cells (cells x genes, log1p-normalised) with real reference cells on the same genes.

    ceiling_margin  log1p units allowed above the reference's global maximum (0.5 is about 1.65x in counts)
    share_factor    allowed multiple of the largest single-gene share seen in a reference cell
    gene_margin     log1p units above a gene's own reference maximum before it is listed (2.0 is about 7.4x)
    """
    pred = np.asarray(pred, np.float32); ref = np.asarray(ref, np.float32)
    if pred.shape[1] != ref.shape[1]:
        raise ValueError(f"gene count differs: prediction {pred.shape[1]}, reference {ref.shape[1]}")
    names = np.asarray(genes if genes is not None else np.arange(pred.shape[1])).astype(str)
    non_finite = int((~np.isfinite(pred)).sum())
    pred = np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    negative = int((pred < 0).sum())
    ceiling = float(ref.max()) + ceiling_margin
    over_ceiling = pred > ceiling
    ref_share = float(_top_share(ref).max()); share = _top_share(np.clip(pred, 0, None))
    over_share = share > share_factor * ref_share
    ref_max, pred_max = ref.max(0), pred.max(0)
    excess = np.where(pred_max > 0, pred_max - ref_max, -np.inf)
    listed = [g for g in np.argsort(-excess)[:top] if excess[g] > gene_margin]
    over_gene = (pred > (ref_max + gene_margin)[None, :])
    return {
        "n_cells": int(pred.shape[0]), "n_genes": int(pred.shape[1]),
        "non_finite": non_finite, "negative": negative,
        "ceiling": ceiling, "pred_max": float(pred.max()), "over_ceiling_values": int(over_ceiling.sum()),
        "over_ceiling_cells": int(over_ceiling.any(1).sum()),
        "ref_top_share": ref_share, "pred_top_share": float(share.max()), "over_share_cells": int(over_share.sum()),
        "gene_margin": gene_margin, "over_gene_values": int(over_gene.sum()), "over_gene_genes": int(over_gene.any(0).sum()),
        "worst_genes": [{"gene": names[g], "pred_max": float(pred_max[g]), "ref_max": float(ref_max[g]),
                         "cells": int(over_gene[:, g].sum())} for g in listed],
        "detection_rate_pred": float((pred > 0).mean()), "detection_rate_ref": float((ref > 0).mean()),
        "ok": non_finite == 0 and negative == 0 and not over_ceiling.any() and not over_share.any(),
    }


def format_report(r: dict) -> str:
    lines = [f"{r['n_cells']} cells x {r['n_genes']} genes",
             f"detection rate   prediction {r['detection_rate_pred']:.3f}   reference {r['detection_rate_ref']:.3f}",
             f"non-finite {r['non_finite']}   negative {r['negative']}",
             f"ceiling     largest predicted value {r['pred_max']:.2f}, limit {r['ceiling']:.2f}: "
             f"{r['over_ceiling_values']} values in {r['over_ceiling_cells']} cells above it",
             f"top share   largest single-gene share {r['pred_top_share']:.3f} (reference {r['ref_top_share']:.3f}): "
             f"{r['over_share_cells']} cells above the limit",
             f"to look at  {r['over_gene_values']} values in {r['over_gene_genes']} genes are more than "
             f"{r['gene_margin']} above that gene's reference maximum (not part of the verdict)"]
    for w in r["worst_genes"]:
        lines.append(f"  {w['gene']:14s} predicted max {w['pred_max']:.2f}   reference max {w['ref_max']:.2f}   {w['cells']} cells")
    lines.append("RESULT: " + ("no impossible values found" if r["ok"] else "values found that no reference cell has"))
    return "\n".join(lines)
