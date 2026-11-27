"""Helpers that build per-lineage developmental directions from external data (allowed stages only).

Uses the Qiu 2024 cell type x stage mean table (forbidden-stage rows removed) and the Feng 2022 and
Feulner 2026 heart datasets. Called by step1_maturity.build_concordant_external_axes.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
from sklearn.decomposition import PCA

from . import counts, dataio

QIU_EXP = dataio.DATA / "external" / "qiu_exp" / "qiu_exp_allowed.parquet"   # Qiu 2024 mean table, forbidden-stage rows removed

CARDIAC_EARLY = ["First_heart_field", "Second_heart_field", "Endocardial_cells", "Endothelium", "Gut",
                 "Lateral_plate_and_intermediate_mesoderm", "Pre_epidermal_keratinocytes", "Neural_crest_PNS_glia",
                 "Primitive_erythroid_cells", "Pericytes"]

def at(m: pd.DataFrame, lo: float, hi: float):
    """Mean over the days in [lo, hi]; None if the cell type has none."""
    c = [t for t in m.columns if lo - 1e-6 <= t <= hi + 1e-6]
    return m[c].mean(1).to_numpy() if c else None

def qiu_table(genes: list[str], celltypes: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """{celltype: DataFrame(index = genes, columns = day, values = mean expression)}; absent (all-zero) days dropped."""
    df = pd.read_parquet(QIU_EXP, filters=[("celltype", "in", celltypes)] if celltypes else None)
    out = {}
    for ct, d in df.groupby("celltype", observed=True):
        m = d.pivot_table(index="gene", columns="t", values="exp", aggfunc="mean", observed=True).reindex(genes).fillna(0.0)
        out[ct] = m.loc[:, m.max(0) > 0].astype(np.float32)
    return out

QIU_LINEAGE_MAP: dict[str, list[tuple[str, list[str]]]] = {
    "CM": [
        ("First_heart_field", ["Ventricular_cardiomyocytes", "Atrial_cardiomyocytes"]),
    ],
    "Progenitor": [
        ("Second_heart_field", ["Ventricular_cardiomyocytes", "Atrial_cardiomyocytes", "Fibroblasts"]),
        ("Lateral_plate_and_intermediate_mesoderm", ["Fibroblasts", "Myofibroblasts", "Pericytes"]),
        ("Dermomyotome", ["Myoblasts", "Muscle_progenitor_cells", "Fibroblasts"]),
        ("Sclerotome", ["Early_chondrocytes", "Fibroblasts"]),
    ],
    "Endo": [
        ("Endocardial_cells", ["Endocardial_cells"]),
        ("Endothelium", ["Endothelium", "Arterial_endothelial_cells", "Venous_and_capillary_endothelial_cells", "Microvascular_endothelial_cells"]),
    ],
    "Epi": [
        ("Lateral_plate_and_intermediate_mesoderm", ["Fibroblasts", "Myofibroblasts"]),
        ("Fibroblasts", ["Fibroblasts", "Myofibroblasts"]),
        ("Pericytes", ["Pericytes"]),
    ],
    "Endoderm": [
        ("Gut", ["Gut", "Foregut_epithelial_cells", "Lung_progenitor_cells"]),
        ("Hepatocytes", ["Hepatocytes"]),
    ],
    "Ectoderm": [
        ("Pre_epidermal_keratinocytes", ["Pre_epidermal_keratinocytes"]),
        ("Branchial_arch_epithelium", ["Branchial_arch_epithelium"]),
        ("Amniotic_ectoderm", ["Amniotic_ectoderm"]),
    ],
    "NCC": [
        ("Neural_crest_PNS_glia", ["Neural_crest_PNS_glia", "Facial_mesenchyme"]),
        ("Facial_mesenchyme", ["Facial_mesenchyme"]),
    ],
    "Blood": [
        ("Primitive_erythroid_cells", ["Primitive_erythroid_cells"]),
    ],
    "Macrophage": [
        ("Border_associated_macrophages", ["Border_associated_macrophages"]),
        ("Monocytes", ["Monocytes", "Border_associated_macrophages"]),
    ],
    "EXEM": [
        ("Extraembryonic_visceral_endoderm", ["Extraembryonic_visceral_endoderm"]),
        ("Lateral_plate_and_intermediate_mesoderm", ["Fibroblasts"]),
    ],
}

def all_qiu_mapped_cts() -> list[str]:
    s = set(CARDIAC_EARLY) | {"Ventricular_cardiomyocytes", "Atrial_cardiomyocytes"}
    for pairs in QIU_LINEAGE_MAP.values():
        for e_ct, l_cts in pairs:
            s.add(e_ct)
            s.update(l_cts)
    return sorted(s)

def calibrate_qiu_vec(q_vec: np.ndarray, target_expm1_sum: float = 7200.0) -> np.ndarray:
    """Rescale a Qiu `exp` vector (whose raw sum(expm1) is ~24,000 in nuclear units)
    into single-cell log1p-CP10K scale (where whole-cell sum(expm1(mean_log1p)) is ~7,200).
    """
    if q_vec is None:
        return None
    y = np.expm1(np.clip(q_vec.astype(np.float64), 0.0, 20.0))
    tot = float(y.sum())
    if tot <= 1e-9:
        return np.zeros_like(q_vec, dtype=np.float32)
    return np.log1p(y * (target_expm1_sum / tot)).astype(np.float32)

def qiu_lineage_directions(
    genes: list[str],
    early: tuple[float, float],
    late: tuple[float, float] = (13.75, 14.75),
    calibrate: bool = True,
    base_lineage_means: dict[str, np.ndarray] | None = None,
    nuclear_damp: bool = True,
    tab: dict | None = None,
) -> dict[str, np.ndarray]:
    """Per-coarse-lineage developmental directions from Qiu 2024 cell-type x time table."""
    if tab is None:
        tab = qiu_table(list(genes), celltypes=all_qiu_mapped_cts())

    #Estimate target expm1 sum from base if provided
    expm1_target = 7200.0
    if base_lineage_means:
        sums = [float(np.expm1(m).sum()) for m in base_lineage_means.values() if m is not None]
        if sums:
            expm1_target = float(np.median(sums))

    out: dict[str, np.ndarray] = {}
    for L, pairs in QIU_LINEAGE_MAP.items():
        ds = []
        e_vecs = []
        for e_ct, l_cts in pairs:
            if e_ct not in tab:
                continue
            e = at(tab[e_ct], *early)
            ls = [at(tab[c], *late) for c in l_cts if c in tab]
            ls = [x for x in ls if x is not None]
            if e is None or not ls:
                continue
            l_mean = np.mean(ls, axis=0)
            if calibrate:
                e = calibrate_qiu_vec(e, expm1_target)
                l_mean = calibrate_qiu_vec(l_mean, expm1_target)
            ds.append(l_mean - e)
            e_vecs.append(e)
        if not ds:
            continue
        d_L = np.mean(ds, axis=0).astype(np.float32)
        if nuclear_damp and base_lineage_means and L in base_lineage_means:
            q_e = np.mean(e_vecs, axis=0)
            b_m = base_lineage_means[L]
            # Suppress nuclear-only lncRNAs / intronic transcripts where Qiu early >> whole-cell base
            damp = np.minimum(1.0, (b_m + 0.08) / (q_e + 0.08))
            # Only damp where q_e is substantially inflated over base whole-cell expression
            inflated = q_e > (1.8 * b_m + 0.15)
            d_L = np.where(inflated, d_L * damp, d_L).astype(np.float32)
        out[L] = d_L
    return out

def feulner_feng_tech_discrepancy(genes: list[str], seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Compare E14.5 whole-cell heart profiles between Feulner 2026 (Drop-seq) and Feng 2022 (10x)
    at matched sequencing depth (~2,073 UMIs/cell) across CM, Endo, and Epi lineages.

    Returns `(tech_rms, in_both)` where `tech_rms[g]` is the cross-platform E14.5 discrepancy of gene g
    (used for Empirical-Bayes shrinkage of single-atlas batch/strain outliers; uses zero truth data).
    """
    fl = ad.read_h5ad(dataio.DATA / "external" / "feulner2026" / "feulner2026.h5ad")
    fg = ad.read_h5ad(dataio.FENG)

    fl_C = fl.raw.X if fl.raw is not None else fl.X
    fl_syms = fl.var["feature_name"].astype(str).values
    fl_map = {}
    for idx_g, s in enumerate(fl_syms):
        if s not in fl_map:
            fl_map[s] = idx_g
    fg_map = {g: i for i, g in enumerate(fg.var_names)}

    common = [g for g in genes if g in fl_map and g in fg_map]
    pos = np.array([genes.index(g) for g in common], dtype=np.int64)
    fl_cols = np.array([fl_map[g] for g in common], dtype=np.int64)
    fg_cols = np.array([fg_map[g] for g in common], dtype=np.int64)
    in_both = np.zeros(len(genes), dtype=bool)
    in_both[pos] = True

    fl_e14 = (fl.obs["age"].astype(str).values == "E14.5")
    fg_e14 = (fg.obs["stage"].astype(str).values == "E14.5")

    d_fl = float(np.median(np.asarray(fl_C[fl_e14].sum(1)).ravel()))
    d_fg = float(np.median(np.asarray(fg.X[fg_e14].sum(1)).ravel()))
    d_match = min(d_fl, d_fg)

    fl_ct = fl.obs["celltype_cluster_annotation"].astype(str).values
    fg_br = fg.obs["cell_type_broad"].astype(str).values

    fl_groups = {
        "CM": np.isin(fl_ct, ["Ventricular Cardiomyocyte", "Trabecular Cardiomyocyte", "Atrial Cardiomyocyte 1", "Atrial Cardiomyocyte 2", "Sinoatrial Node/Cardiac Conduction"]),
        "Endo": np.isin(fl_ct, ["Endocardial", "Valve Endothelium", "Vascular Endothelium", "Arterial Endothelium", "Lymphatic Endothelium"]),
        "Epi": np.isin(fl_ct, ["Epicardial", "Cardiac Fibroblast 1", "Valve Interstitial Cell", "Vascular Smooth Muscle 1", "Pericyte"]),
    }
    fg_groups = {
        "CM": fg_br == "cardiomyocyte",
        "Endo": fg_br == "endothelial",
        "Epi": np.isin(fg_br, ["epicardial", "fibroblast-like"]),
    }

    sq_diffs = []
    for L in ("CM", "Endo", "Epi"):
        m1 = fl_e14 & fl_groups[L]
        m2 = fg_e14 & fg_groups[L]
        if m1.sum() < 30 or m2.sum() < 30:
            continue
        X1 = counts.lognorm(counts.redepth(fl_C[m1], d_match / d_fl, None, seed=seed))[:, fl_cols]
        X2 = counts.lognorm(counts.redepth(fg.X[m2], d_match / d_fg, None, seed=seed))[:, fg_cols]
        diff = np.asarray(X1.mean(0)).ravel() - np.asarray(X2.mean(0)).ravel()
        sq_diffs.append(diff ** 2)

    tech_rms = np.zeros(len(genes), dtype=np.float32)
    if sq_diffs:
        tech_rms[pos] = np.sqrt(np.mean(sq_diffs, axis=0)).astype(np.float32)
    return tech_rms, in_both
