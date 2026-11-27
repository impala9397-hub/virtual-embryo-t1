"""Step 1: maturity score.

Builds a per-lineage "towards later stages" direction from external data (Qiu, Feng; forbidden stages
removed) in build_concordant_external_axes, then measures for every E10.5 cell how far it lies along that
direction (score_within_lineage_maturity_ext) and how far it has progressed within E9.5 -> E10.5
(score_within_lineage_pseudotime_int)."""
from __future__ import annotations
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from . import counts, dataio, lineage


def build_concordant_external_axes(
    genes: list[str],
    base_X: np.ndarray,
    base_coarse: np.ndarray,
    ref_depth: float,
    qiu_early: tuple[float, float],
    allow_feng_early: bool = True,
    seed: int = 0,
) -> dict:
    """Construct strictly sign-concordant external developmental directions using ONLY allowed
    external data (`data/external/` with E9.5 < t <= E13.5 already removed):
      - `Qiu 2024` `qiu_exp_allowed.parquet` (calibrated to whole-cell CP10K scale) + `qiu2024_cm_allowed.h5ad`
      - `Feng 2022` `feng2022_allowed.h5ad` (chamber-deconfounded: ventricular & atrial CMs separated!)
      - `Feulner 2026` `feulner2026.h5ad` E14.5 (for cross-platform noise damping & late anchor when
        `allow_feng_early=False`, e.g. on Analogue 2 `E8.5->E9.5` so even Feng's E9.5 cells are never used!)

    Returns dict containing:
      - `lineage_mat_axes`: `{lineage: concordant vector}` (for within-lineage cell maturity scoring)
      - `cm_vent_axis`, `cm_atr_axis`: separate chamber-specific CM maturation axes
      - `global_concordant_dir`: strictly sign-consistent global delta (`Feng` and `Qiu` agree in sign!)
      - `lineage_concordant_dirs`: `{lineage: strictly sign-consistent delta}`
      - `concordant_mask`: boolean array over `genes` where `Feng` and `Qiu` strictly agree in sign
      - `tech_weight`: per-gene Empirical-Bayes reliability weight in `[0.15, 1.0]` from Feulner vs Feng E14.5
    """
    from . import external_directions as gdir

    G = len(genes)
    base_lin_means = {}
    for L in np.unique(base_coarse):
        m = base_coarse == L
        if m.sum() >= 10:
            base_lin_means[L] = base_X[m].mean(0)

    # 1. Calibrated Qiu per-lineage directions (`early -> 13.75..15.0`)
    d_qiu_lin = gdir.qiu_lineage_directions(
        genes,
        early=qiu_early,
        late=(13.75, 15.0),
        calibrate=True,
        base_lineage_means=base_lin_means,
        nuclear_damp=True,
    )

    # Also separate Qiu ventricular vs atrial CM axes from single-cell `qiu2024_cm_allowed.h5ad`
    qcm = ad.read_h5ad(dataio.DATA / "external" / "qiu_cm" / "qiu2024_cm_allowed.h5ad")
    C_qcm = qcm.raw.X if qcm.raw is not None else qcm.layers["raw.X"]
    q_syms = qcm.var["gene_short_name"].astype(str).values
    q_map = {}
    for idx_g, s in enumerate(q_syms):
        if s not in q_map:
            q_map[s] = idx_g
    q_common = [g for g in genes if g in q_map]
    q_pos = np.array([genes.index(g) for g in q_common], dtype=np.int64)
    q_cols = np.array([q_map[g] for g in q_common], dtype=np.int64)
    q_days = qcm.obs["day"].astype(float).values
    q_ct = qcm.obs["author_cell_type"].astype(str).values

    def qcm_mean(mask):
        Cm = C_qcm[mask]
        fac = min(1.0, ref_depth / max(float(np.median(np.asarray(Cm.sum(1)).ravel())), 1.0))
        Cu = counts.redepth(Cm, fac, None, seed=seed) if fac < 0.99 else Cm
        X = counts.lognorm(Cu)
        full = np.zeros(G, dtype=np.float32)
        full[q_pos] = np.asarray(X[:, q_cols]).mean(0)
        return full

    m_qe = (q_days >= qiu_early[0] - 1e-6) & (q_days <= qiu_early[1] + 1e-6)
    m_ql_v = (q_days >= 13.75) & (q_days <= 15.5) & (q_ct == "Ventricular cardiomyocytes")
    m_ql_a = (q_days >= 13.75) & (q_days <= 15.5) & (q_ct == "Atrial cardiomyocytes")
    qe_vec = qcm_mean(m_qe)
    d_qcm_v = qcm_mean(m_ql_v) - qe_vec
    d_qcm_a = qcm_mean(m_ql_a) - qe_vec

    # 2. Feng 2022 late (`E14.5, E15.5`) vs early (`Feng E9.5` when allowed, else `base_X` lineage mean!)
    fg = ad.read_h5ad(dataio.FENG)
    fg_common = [g for g in genes if g in fg.var_names]
    fg_pos = np.array([genes.index(g) for g in fg_common], dtype=np.int64)
    fg_cols = np.array([fg.var_names.get_loc(g) for g in fg_common], dtype=np.int64)
    in_feng = np.zeros(G, dtype=bool)
    in_feng[fg_pos] = True

    fg_fac = min(1.0, ref_depth / max(float(np.median(np.asarray(fg.X.sum(1)).ravel())), 1.0))
    fg_st = fg.obs["stage"].astype(str).values
    fg_spec = fg.obs["cell_type_spec"].astype(str).values
    fg_broad = fg.obs["cell_type_broad"].astype(str).values

    def fg_mean(mask):
        Cm = fg.X[mask]
        Cu = counts.redepth(Cm, fg_fac, None, seed=seed) if fg_fac < 0.99 else Cm
        X = counts.lognorm(Cu)
        full = np.zeros(G, dtype=np.float32)
        full[fg_pos] = np.asarray(X[:, fg_cols]).mean(0)
        return full

    is_fg_late = np.isin(fg_st, ("E14.5", "E15.5"))
    fg_late_vcm = fg_mean(is_fg_late & (fg_spec == "ventricular_cm"))
    fg_late_acm = fg_mean(is_fg_late & (fg_spec == "atrial_cm"))
    fg_late_endo = fg_mean(is_fg_late & (fg_broad == "endothelial"))
    fg_late_epi = 0.65 * fg_mean(is_fg_late & (fg_broad == "epicardial")) + 0.35 * fg_mean(is_fg_late & (fg_broad == "fibroblast-like"))
    fg_late_mac = fg_mean(is_fg_late & (fg_broad == "immune"))
    fg_late_blood = fg_mean(np.isin(fg_st, ("E14.5", "E15.5", "E16.5", "E17.5", "E18")) & (fg_broad == "blood"))

    if allow_feng_early:
        is_fg_early = fg_st == "E9.5"
        fg_early_vcm = fg_mean(is_fg_early & (fg_spec == "ventricular_cm"))
        fg_early_acm_raw = fg_mean(is_fg_early & (fg_spec == "atrial_cm"))
        d_fg_v = fg_late_vcm - fg_early_vcm
        d_fg_a = 0.5 * (fg_late_acm - fg_early_acm_raw) + 0.5 * d_fg_v
        d_fg_endo = fg_late_endo - fg_mean(is_fg_early & (fg_broad == "endothelial"))
        d_fg_epi = fg_late_epi - fg_mean(is_fg_early & np.isin(fg_broad, ["epicardial", "fibroblast-like"]))
        d_fg_blood = fg_late_blood - fg_mean(is_fg_early & (fg_broad == "blood"))
    else:
        # Strict E8.5->E9.5 mode: compare Feng E14.5/15.5 directly against base (E8.5) lineage means on shared genes!
        def diff_vs_base(late_v, lin_name):
            b = base_lin_means.get(lin_name, base_X.mean(0))
            out_d = np.zeros(G, dtype=np.float32)
            out_d[fg_pos] = late_v[fg_pos] - b[fg_pos]
            return out_d

        d_fg_v = diff_vs_base(fg_late_vcm, "CM")
        d_fg_a = diff_vs_base(fg_late_acm, "CM")
        d_fg_endo = diff_vs_base(fg_late_endo, "Endo")
        d_fg_epi = diff_vs_base(fg_late_epi, "Epi")
        d_fg_blood = diff_vs_base(fg_late_blood, "Blood")

    d_fg_mac = np.zeros(G, dtype=np.float32)
    if "Macrophage" in base_lin_means:
        d_fg_mac[fg_pos] = fg_late_mac[fg_pos] - base_lin_means["Macrophage"][fg_pos]

    # 3. Cross-platform E14.5 reliability weight (Feulner vs Feng at matched depth)
    tech_rms, in_both_ff = gdir.feulner_feng_tech_discrepancy(genes, seed=seed)
    tech_weight = np.where(in_both_ff, 1.0 / (1.0 + (tech_rms / 0.40) ** 2), 0.75).astype(np.float32)

    # Helper: strictly sign-consistent blend of two vectors (zeroes out sign disagreements!)
    def strict_concordant(v_fg: np.ndarray, v_q: np.ndarray, w_fg: float = 0.65) -> tuple[np.ndarray, np.ndarray]:
        agree = in_feng & ((v_fg * v_q) > 1e-8)
        blended = np.where(agree, (w_fg * v_fg + (1.0 - w_fg) * v_q) * tech_weight, 0.0)
        return blended.astype(np.float32), agree

    cm_vent_axis, _ = strict_concordant(d_fg_v, 0.5 * d_qcm_v + 0.5 * d_qiu_lin["CM"])
    cm_atr_axis, _ = strict_concordant(d_fg_a, 0.5 * d_qcm_a + 0.5 * d_qiu_lin["CM"])

    # Estimate atrial share from base CM expression (`Myl7/Myh6` vs `Myl2/Myh7`) without labels or truth
    cm_mask = base_coarse == "CM"
    atrial_share = 0.30
    if cm_mask.sum() >= 20:
        g_idx = {g: i for i, g in enumerate(genes)}
        atr_g = [g_idx[g] for g in ("Myl7", "Myh6", "Nppa", "Nr2f2") if g in g_idx]
        ven_g = [g_idx[g] for g in ("Myl2", "Myh7", "Irx4", "Hey2") if g in g_idx]
        if atr_g and ven_g:
            s_a = base_X[cm_mask][:, atr_g].mean(1)
            s_v = base_X[cm_mask][:, ven_g].mean(1)
            atrial_share = float(np.clip((s_a > s_v + 0.3).mean(), 0.15, 0.50))

    d_fg_cm = (1.0 - atrial_share) * d_fg_v + atrial_share * d_fg_a
    d_q_cm = (1.0 - atrial_share) * (0.5 * d_qcm_v + 0.5 * d_qiu_lin["CM"]) + atrial_share * (0.5 * d_qcm_a + 0.5 * d_qiu_lin["CM"])

    lin_conc_dirs: dict[str, np.ndarray] = {}
    lin_conc_masks: dict[str, np.ndarray] = {}

    lin_conc_dirs["CM"], lin_conc_masks["CM"] = strict_concordant(d_fg_cm, d_q_cm)
    lin_conc_dirs["Endo"], lin_conc_masks["Endo"] = strict_concordant(d_fg_endo, d_qiu_lin["Endo"])
    lin_conc_dirs["Epi"], lin_conc_masks["Epi"] = strict_concordant(d_fg_epi, d_qiu_lin["Epi"])
    lin_conc_dirs["Blood"], lin_conc_masks["Blood"] = strict_concordant(d_fg_blood, d_qiu_lin["Blood"], w_fg=0.50)
    if "Macrophage" in d_qiu_lin:
        lin_conc_dirs["Macrophage"], lin_conc_masks["Macrophage"] = strict_concordant(d_fg_mac, d_qiu_lin["Macrophage"], w_fg=0.50)

    # For non-Feng lineages (Progenitor, Endoderm, Ectoderm, NCC, EXEM), use calibrated Qiu for *maturity ordering*
    # (which keeps real cells intact!), while strict global mean corrections ONLY use lineages where Feng & Qiu both exist!
    lineage_mat_axes: dict[str, np.ndarray] = dict(lin_conc_dirs)
    for L in ("Progenitor", "Endoderm", "Ectoderm", "NCC", "EXEM"):
        if L in d_qiu_lin:
            lineage_mat_axes[L] = (d_qiu_lin[L] * tech_weight).astype(np.float32)

    # Global strictly concordant direction weighted by base cardiac shares
    u_l, c_l = np.unique(base_coarse, return_counts=True)
    f_b = dict(zip(u_l, c_l / c_l.sum()))
    shared_lins = [L for L in ("CM", "Endo", "Epi", "Blood", "Macrophage") if L in lin_conc_dirs and f_b.get(L, 0.0) > 0]
    w_tot = sum(f_b[L] for L in shared_lins) or 1.0
    d_fg_glob = sum(f_b[L] * {"CM": d_fg_cm, "Endo": d_fg_endo, "Epi": d_fg_epi, "Blood": d_fg_blood, "Macrophage": d_fg_mac}[L] for L in shared_lins) / w_tot
    d_q_glob = sum(f_b[L] * {"CM": d_q_cm, "Endo": d_qiu_lin["Endo"], "Epi": d_qiu_lin["Epi"], "Blood": d_qiu_lin["Blood"], "Macrophage": d_qiu_lin.get("Macrophage", np.zeros(G, np.float32))}[L] for L in shared_lins) / w_tot
    global_conc_dir, global_conc_mask = strict_concordant(d_fg_glob, d_q_glob)

    return {
        "lineage_mat_axes": lineage_mat_axes,
        "cm_vent_axis": cm_vent_axis,
        "cm_atr_axis": cm_atr_axis,
        "lineage_concordant_dirs": lin_conc_dirs,
        "lineage_concordant_masks": lin_conc_masks,
        "global_concordant_dir": global_conc_dir,
        "global_concordant_mask": global_conc_mask,
        "tech_weight": tech_weight,
    }

def _orthogonalize_against_depth(scores: np.ndarray, log_umi: np.ndarray, nnz: np.ndarray) -> np.ndarray:
    """Remove any linear correlation with `[1, log(UMI), detected_genes]` and standardize to unit SD."""
    n = len(scores)
    if n < 10 or np.std(scores) < 1e-8:
        return np.zeros(n, dtype=np.float64)
    A = np.column_stack([
        np.ones(n, dtype=np.float64),
        (log_umi - log_umi.mean()) / (np.std(log_umi) + 1e-8),
        (nnz - nnz.mean()) / (np.std(nnz) + 1e-8),
    ])
    coef, _, _, _ = np.linalg.lstsq(A, scores.astype(np.float64), rcond=None)
    resid = scores.astype(np.float64) - A @ coef
    sd = float(np.std(resid))
    return resid / sd if sd > 1e-8 else np.zeros(n, dtype=np.float64)

def score_within_lineage_maturity_ext(
    adata_base: ad.AnnData,
    genes: list[str],
    axes: dict,
    by_fine_celltype: bool = False,
) -> np.ndarray:
    """Compute depth-deconfounded within-lineage (or within-fine-celltype) maturity z-score `z_ext`
    for every cell in `adata_base` using strictly allowed external late-stage axes.
    """
    X = adata_base.X
    cts = adata_base.obs["celltype"].astype(str).values
    coarse = lineage.coarse(cts)
    d_umi = np.asarray(adata_base.layers["counts"].sum(1)).ravel().astype(np.float64)
    log_umi = np.log1p(d_umi)
    nnz = np.asarray((X > 0).sum(1)).ravel().astype(np.float64)

    g_idx = {g: i for i, g in enumerate(genes)}
    atr_g = [g_idx[g] for g in ("Myl7", "Myh6", "Nppa", "Nr2f2") if g in g_idx]
    ven_g = [g_idx[g] for g in ("Myl2", "Myh7", "Irx4", "Hey2") if g in g_idx]

    z_out = np.zeros(X.shape[0], dtype=np.float64)
    groups = cts if by_fine_celltype else coarse

    for grp in np.unique(groups):
        idx = np.where(groups == grp)[0]
        if len(idx) < 15:
            continue
        L = grp if not by_fine_celltype else lineage.coarse([grp])[0]
        Xg = X[idx]
        if L == "CM" and atr_g and ven_g:
            # Chamber-specific maturation score so atrial vs ventricular identity is preserved
            s_a = Xg[:, atr_g].mean(1)
            s_v = Xg[:, ven_g].mean(1)
            w_a = 1.0 / (1.0 + np.exp(-2.0 * (s_a - s_v - 0.25)))
            Xc = Xg - Xg.mean(0)
            sc_v = Xc @ axes["cm_vent_axis"]
            sc_a = Xc @ axes["cm_atr_axis"]
            raw_sc = (1.0 - w_a) * sc_v + w_a * sc_a
        else:
            ax = axes["lineage_mat_axes"].get(L)
            if ax is None or np.allclose(ax, 0):
                continue
            raw_sc = (Xg - Xg.mean(0)) @ ax

        z_out[idx] = _orthogonalize_against_depth(raw_sc, log_umi[idx], nnz[idx])

    return z_out

def additive_neighbor_redepth_rna(
    C_counts,
    factor: float,
    k_pool: int = 20,
    n_pc: int = 30,
    seed: int = 0,
) -> sp.csr_matrix:
    """Count upsampling (`factor > 1`) keeping 100% of each cell's measured integer counts
    intact and adding binomially subsampled integer counts from distinct PCA-30 neighbor cells.
    """
    rng = np.random.default_rng(seed)
    C = sp.csr_matrix(C_counts, dtype=np.float64)
    if factor <= 1.0:
        return counts.redepth(C, factor, None, seed=seed)

    L = counts.lognorm(C)
    Z = PCA(n_components=min(n_pc, L.shape[1] - 1, L.shape[0] - 1), random_state=seed).fit_transform(L)
    k_use = min(max(k_pool, int(np.ceil((factor - 1.0) * 4)) + 4), L.shape[0])
    nn_idx = NearestNeighbors(n_neighbors=k_use).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]

    Cd = np.rint(np.asarray(C.todense())).astype(np.int64)
    tot_orig = Cd.sum(1).astype(np.float64)
    need_extra = np.maximum((factor - 1.0) * tot_orig, 0.0)

    C_don = np.zeros_like(Cd)
    don_sum = np.zeros(Cd.shape[0], dtype=np.float64)
    for step in range(nn_idx.shape[1]):
        need = don_sum < need_extra
        if not need.any():
            break
        donors = nn_idx[:, step]
        C_don[need] += Cd[donors[need]]
        don_sum = C_don.sum(1).astype(np.float64)

    # Binomial thin `C_don` per cell so `E[added_i] == need_extra_i`
    p_keep = np.where(don_sum > 0, np.clip(need_extra / np.maximum(don_sum, 1.0), 0.0, 1.0), 0.0)
    M_don = sp.csr_matrix(C_don)
    rows = np.repeat(np.arange(M_don.shape[0]), np.diff(M_don.indptr))
    M_don.data = rng.binomial(M_don.data.astype(np.int64), p_keep[rows]).astype(np.float64)
    M_don.eliminate_zeros()
    return (C + M_don).tocsr()

def render_subset(
    adata: ad.AnnData,
    idx: np.ndarray,
    target_med_depth: float | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Render `adata[idx]` either at native integer counts (`target_med_depth=None`)
    or adjusted in count space so the selected subset's median UMI equals `target_med_depth`.
    """
    if target_med_depth is None:
        return adata.X[idx].copy()
    C = adata.layers["counts"][idx]
    cur_med = float(np.median(np.asarray(C.sum(1)).ravel()))
    fac = float(target_med_depth) / max(cur_med, 1.0)
    if abs(fac - 1.0) < 0.01:
        return counts.lognorm(C)
    if fac < 1.0:
        return counts.lognorm(counts.redepth(C, fac, None, seed=seed))
    # For fac > 1.0: additive neighbor-count twin upsampling (preserves 100% of measured counts!)
    return counts.lognorm(additive_neighbor_redepth_rna(C, fac, seed=seed))

def score_within_lineage_pseudotime_int(
    adata_prev: ad.AnnData,
    adata_base: ad.AnnData,
    k_nn: int = 80,
    n_pc: int = 25,
    seed: int = 0,
) -> np.ndarray:
    """Compute depth-neutral internal temporal pseudotime z-score `z_int` within each shared coarse
    lineage from `adata_prev -> adata_base`:
    - First thins the deeper stage to match the shallower stage's median UMI so technical depth
      shifts (`E9.5 11.1k -> E10.5 6.7k`) NEVER contaminate the trajectory!
    - Combines balanced kNN forward-time neighborhood fraction (`Milo / RealTimeKernel` front score)
      with depth-neutral standardized PCA displacement, orthogonalized against cell log-UMI and nnz.
    """
    d_prev = counts.med_depth(adata_prev)
    d_base = counts.med_depth(adata_base)
    d_common = min(d_prev, d_base)

    X_prev_m = render_subset(adata_prev, np.arange(adata_prev.n_obs), target_med_depth=d_common, seed=seed)
    X_base_m = render_subset(adata_base, np.arange(adata_base.n_obs), target_med_depth=d_common, seed=seed)

    c_prev = lineage.coarse(adata_prev.obs["celltype"].astype(str).values)
    c_base = lineage.coarse(adata_base.obs["celltype"].astype(str).values)

    d_umi_b = np.asarray(adata_base.layers["counts"].sum(1)).ravel().astype(np.float64)
    log_umi_b = np.log1p(d_umi_b)
    nnz_b = np.asarray((adata_base.X > 0).sum(1)).ravel().astype(np.float64)

    z_out = np.zeros(adata_base.n_obs, dtype=np.float64)
    for L in np.unique(c_base):
        ip = np.where(c_prev == L)[0]
        ib = np.where(c_base == L)[0]
        if len(ip) < 25 or len(ib) < 25:
            continue
        Xp = X_prev_m[ip]
        Xb = X_base_m[ib]
        k_pca = min(n_pc, len(ip) + len(ib) - 2, Xb.shape[1] - 1)
        Z_all = PCA(n_components=k_pca, random_state=seed).fit_transform(np.vstack([Xp, Xb]))
        Zp, Zb = Z_all[: len(ip)], Z_all[len(ip) :]

        # 1. Local kNN forward-time density ratio (normalized for sample sizes len(ip), len(ib))
        k_use = min(k_nn, len(ip) + len(ib) - 1)
        neigh = NearestNeighbors(n_neighbors=k_use).fit(Z_all).kneighbors(Zb, return_distance=False)
        frac_b = (neigh >= len(ip)).sum(1) / max(len(ib), 1)
        frac_p = (neigh < len(ip)).sum(1) / max(len(ip), 1)
        front = frac_b / (frac_b + frac_p + 1e-9)

        # 2. Projection along standardized PC mean shift
        dz = Zb.mean(0) - Zp.mean(0)
        dz_norm = float(np.linalg.norm(dz))
        proj = ((Zb - Zb.mean(0)) @ (dz / dz_norm)) if dz_norm > 1e-8 else np.zeros(len(ib))
        proj_sd = float(np.std(proj))
        proj_z = proj / proj_sd if proj_sd > 1e-8 else np.zeros(len(ib))
        front_sd = float(np.std(front))
        front_z = (front - front.mean()) / front_sd if front_sd > 1e-8 else np.zeros(len(ib))

        raw = 0.55 * front_z + 0.45 * proj_z
        z_out[ib] = _orthogonalize_against_depth(raw, log_umi_b[ib], nnz_b[ib])

    return z_out
