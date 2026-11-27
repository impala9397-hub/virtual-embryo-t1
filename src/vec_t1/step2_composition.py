"""Step 2, part 1: target lineage proportions.

Sets the E12.5 lineage proportions from the consistent composition trend over three stages (E8.5, E9.5,
E10.5) and textbook knowledge (more epicardium and valve progenitors). External data (Feng, allowed stages)
serves only as a reference for late-stage composition. The blood surge (a dissection difference) is not followed."""
from __future__ import annotations
import numpy as np
import pandas as pd
import anndata as ad
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from . import dataio, lineage


ALL_COARSE = (
    "CM",
    "Endo",
    "Epi",
    "Macrophage",
    "Progenitor",
    "EXEM",
    "Endoderm",
    "Ectoderm",
    "NCC",
    "Blood",
)

CARDIAC_CORE = ("CM", "Endo", "Epi", "Macrophage")

COLLAR_LINEAGES = ("Endoderm", "Ectoderm")

_EXT_COUNTS_CACHE: dict | None = None

def normalize_comp(f: dict[str, float], keys: tuple[str, ...] = ALL_COARSE) -> dict[str, float]:
    """Return a non-negative normalized probability dict over `keys`."""
    raw = {k: max(float(f.get(k, 0.0)), 0.0) for k in keys}
    s = sum(raw.values())
    if s <= 0:
        return {k: 1.0 / len(keys) for k in keys}
    return {k: v / s for k, v in raw.items()}

def external_allowed_count_priors() -> dict:
    """Extract and cache strictly allowed cell-count compositions from:
      1. `Feulner 2026` E14.5 whole-heart Drop-seq (`n=8,889` cells; zero forbidden window)
      2. `Feng 2022` E14.5 + E15.5 chamber-zone 10x (`n=4,141` cells) and E9.5 (`n=882` cells)
      3. `Qiu 2024` `qiu2024_cm_allowed.h5ad` cardiogenic SHF/(FHF+SHF) depletion & late V:A ratio.
    """
    global _EXT_COUNTS_CACHE
    if _EXT_COUNTS_CACHE is not None:
        return _EXT_COUNTS_CACHE

    # 1. Feulner 2026 E14.5 whole heart
    fl = ad.read_h5ad(dataio.DATA / "external" / "feulner2026" / "feulner2026.h5ad", backed="r")
    e14 = fl.obs[fl.obs["age"].astype(str) == "E14.5"]["celltype_cluster_annotation"].astype(str)
    vc_fl = e14.value_counts().to_dict()

    fl_coarse_counts = {
        "CM": sum(
            vc_fl.get(k, 0)
            for k in (
                "Ventricular Cardiomyocyte",
                "Trabecular Cardiomyocyte",
                "Atrial Cardiomyocyte 1",
                "Atrial Cardiomyocyte 2",
                "Sinoatrial Node/Cardiac Conduction",
            )
        ),
        "Endo": sum(
            vc_fl.get(k, 0)
            for k in (
                "Endocardial",
                "Valve Interstitial Cell",
                "Valve Endothelium",
                "Vascular Endothelium",
                "Arterial Endothelium",
                "Lymphatic Endothelium",
            )
        ),
        "Epi": sum(
            vc_fl.get(k, 0)
            for k in (
                "Epicardial",
                "Cardiac Fibroblast 1",
                "Cardiac Fibroblast 2",
                "Vascular Smooth Muscle 1",
                "Vascular Smooth Muscle 2",
                "Pericyte",
            )
        ),
        "Macrophage": sum(vc_fl.get(k, 0) for k in ("Macrophage 1", "Macrophage 2", "Macrophage 3", "Mast Cell")),
        "NCC": sum(vc_fl.get(k, 0) for k in ("Neuron", "Schwann Cell", "Melanocyte")),
        "Endoderm": vc_fl.get("Chondrocyte (Trachea)", 0),
        "Blood": 0,
        "Progenitor": 0,
        "EXEM": 0,
        "Ectoderm": 0,
    }
    s_fl_all = max(sum(fl_coarse_counts.values()), 1)
    fl_all_shares = {k: fl_coarse_counts[k] / s_fl_all for k in ALL_COARSE}
    s_fl_c4 = max(sum(fl_coarse_counts[k] for k in CARDIAC_CORE), 1)
    fl_cardiac4 = {k: max(fl_coarse_counts[k] / s_fl_c4, 1e-4) for k in CARDIAC_CORE}

    # Feulner E14.5 within-lineage subtype shares
    fl_cm_sub = {
        "CM_Vent_Working": vc_fl.get("Ventricular Cardiomyocyte", 0) + vc_fl.get("Trabecular Cardiomyocyte", 0),
        "CM_Atrial": vc_fl.get("Atrial Cardiomyocyte 1", 0) + vc_fl.get("Atrial Cardiomyocyte 2", 0),
        "CM_SV_Nodal": vc_fl.get("Sinoatrial Node/Cardiac Conduction", 0),
        "CM_OFT_AVC_Canal": 0,
    }
    s_cm = max(sum(fl_cm_sub.values()), 1)
    fl_cm_sub = {k: v / s_cm for k, v in fl_cm_sub.items()}

    fl_endo_sub = {
        "Endo_Chamber": vc_fl.get("Endocardial", 0) + vc_fl.get("Valve Endothelium", 0),
        "Endo_Cushion_VIC": vc_fl.get("Valve Interstitial Cell", 0),
        "Endo_Vascular_BEC": (
            vc_fl.get("Vascular Endothelium", 0)
            + vc_fl.get("Arterial Endothelium", 0)
            + vc_fl.get("Lymphatic Endothelium", 0)
        ),
    }
    s_endo = max(sum(fl_endo_sub.values()), 1)
    fl_endo_sub = {k: v / s_endo for k, v in fl_endo_sub.items()}

    fl_epi_sub = {
        "Epi_Sheet": vc_fl.get("Epicardial", 0),
        "Epi_Mesenchyme_EPDC": (
            vc_fl.get("Cardiac Fibroblast 1", 0)
            + vc_fl.get("Cardiac Fibroblast 2", 0)
            + vc_fl.get("Vascular Smooth Muscle 1", 0)
            + vc_fl.get("Vascular Smooth Muscle 2", 0)
            + vc_fl.get("Pericyte", 0)
        ),
        "Epi_Pericardium": 0,
    }
    s_epi = max(sum(fl_epi_sub.values()), 1)
    fl_epi_sub = {k: v / s_epi for k, v in fl_epi_sub.items()}

    # 2. Feng 2022 chamber-zone counts (E14.5+E15.5 late; E9.5 early ONLY when allowed!)
    fg = ad.read_h5ad(dataio.FENG, backed="r")
    fg_obs = fg.obs[["stage", "cell_type_broad", "cell_type_spec"]].astype(str)
    vc_fg_late = fg_obs[fg_obs["stage"].isin(["E14.5", "E15.5"])]["cell_type_broad"].value_counts().to_dict()
    fg_late_counts = {
        "CM": vc_fg_late.get("cardiomyocyte", 0),
        "Endo": vc_fg_late.get("endothelial", 0),
        "Epi": vc_fg_late.get("epicardial", 0) + vc_fg_late.get("fibroblast-like", 0),
        "Macrophage": vc_fg_late.get("immune", 0),
        "Blood": vc_fg_late.get("blood", 0),
    }
    s_fg_all = max(sum(fg_late_counts.values()), 1)
    fg_all_shares = {k: fg_late_counts.get(k, 0) / s_fg_all for k in ALL_COARSE}
    s_fg_c4 = max(sum(fg_late_counts[k] for k in CARDIAC_CORE), 1)
    fg_cardiac4 = {k: max(fg_late_counts[k] / s_fg_c4, 1e-4) for k in CARDIAC_CORE}

    vc_fg_95 = fg_obs[fg_obs["stage"] == "E9.5"]["cell_type_broad"].value_counts().to_dict()
    fg_95_c4_raw = {
        "CM": vc_fg_95.get("cardiomyocyte", 0),
        "Endo": vc_fg_95.get("endothelial", 0),
        "Epi": vc_fg_95.get("epicardial", 0) + vc_fg_95.get("fibroblast-like", 0),
        "Macrophage": vc_fg_95.get("immune", 0),
    }
    s_fg95 = max(sum(fg_95_c4_raw.values()), 1)
    fg_early95_cardiac4 = {k: max(fg_95_c4_raw[k] / s_fg95, 1e-4) for k in CARDIAC_CORE}

    # 3. Qiu 2024 CM allowed counts (SHF depletion rate & late V:A ratio)
    qcm = ad.read_h5ad(dataio.DATA / "external" / "qiu_cm" / "qiu2024_cm_allowed.h5ad", backed="r")
    q_df = qcm.obs[["day", "author_cell_type"]].copy()
    q_df["day"] = q_df["day"].astype(float)
    q_df["author_cell_type"] = q_df["author_cell_type"].astype(str)

    q85 = q_df[np.isclose(q_df["day"], 8.5)]["author_cell_type"].value_counts().to_dict()
    shf_85 = q85.get("Second heart field", 0) / max(sum(q85.values()), 1)
    q95 = q_df[np.isclose(q_df["day"], 9.5)]["author_cell_type"].value_counts().to_dict()
    shf_95 = q95.get("Second heart field", 0) / max(sum(q95.values()), 1)
    qlate = q_df[(q_df["day"] >= 13.75) & (q_df["day"] <= 15.5)]["author_cell_type"].value_counts().to_dict()
    q_vent = qlate.get("Ventricular cardiomyocytes", 0)
    q_atr = qlate.get("Atrial cardiomyocytes", 0)
    qiu_late_vent_frac = q_vent / max(q_vent + q_atr, 1)

    _EXT_COUNTS_CACHE = {
        "feulner_all": fl_all_shares,
        "feulner_cardiac4": fl_cardiac4,
        "feulner_cm_sub": fl_cm_sub,
        "feulner_endo_sub": fl_endo_sub,
        "feulner_epi_sub": fl_epi_sub,
        "feng_all": fg_all_shares,
        "feng_cardiac4": fg_cardiac4,
        "feng_early95_cardiac4": fg_early95_cardiac4,
        "qiu_shf_frac_85": float(shf_85),
        "qiu_shf_frac_95": float(shf_95),
        "qiu_shf_daily_retention_85_95": float(shf_95 / max(shf_85, 1e-6)),
        "qiu_late_vent_frac": float(qiu_late_vent_frac),
    }
    return _EXT_COUNTS_CACHE

def _gene_module_z(X_sub: np.ndarray, genes: list[str], g_idx: dict[str, int], marker_list: tuple[str, ...]) -> np.ndarray:
    """Mean expression of `marker_list` across `X_sub`, standardized to zero mean and unit SD."""
    cols = [g_idx[g] for g in marker_list if g in g_idx]
    if not cols or len(X_sub) < 5:
        return np.zeros(len(X_sub), dtype=np.float64)
    raw = np.asarray(X_sub[:, cols], dtype=np.float64).mean(1)
    sd = float(np.std(raw))
    if sd < 1e-8:
        return np.zeros(len(X_sub), dtype=np.float64)
    return (raw - float(np.mean(raw))) / sd

def assign_harmonized_subtypes(adata: ad.AnnData, genes: list[str]) -> np.ndarray:
    """Assign stage-invariant, marker-harmonized Level-2 biological sub-states inside each coarse
    lineage using ONLY single-cell marker modules (so `E8.5`, `E9.5`, `E10.5` are partitioned on an
    identical biological footing even where author `obs['celltype']` lumps sub-states together!):

      - `CM` -> `CM_Vent_Working` (`Myl2, Myh7, Irx4, Hey2`), `CM_Atrial` (`Myl7, Myh6, Nr2f2, Nppa` & `Shox2`-low),
                `CM_SV_Nodal` (`Shox2, Hcn4, Tbx18, Tbx3`), `CM_OFT_AVC_Canal` (`Isl1, Rspo3, Bmp2, Vcan, Twist1`).
      - `Endo` -> `Endo_Cushion_VIC` (`Twist1, Sox9, Postn, Vcan, Col3a1, Pdgfra, Msx1, Has2`),
                  `Endo_Vascular_BEC` (`Cldn5, Aplnr, Fabp4, Cd36, Gja5, Flt1` vs `Npr3, Nfatc1`),
                  `Endo_Chamber` (`Npr3, Nfatc1, Cdh5, Pecam1`).
      - `Epi` -> `Epi_Sheet` (`Wt1, Tbx18, Upk3b, Msln, Aldh1a2`),
                 `Epi_Mesenchyme_EPDC` (`Postn, Col1a1, Col3a1, Pdgfra, Tcf21` high & `Upk3b/Wt1` low),
                 `Epi_Pericardium` (remaining coelomic/pericardial cells).
      - `Progenitor` -> `Prog_Early_aSHF_Somitic` (`Isl1, Fgf8, Fgf10, Tbx1, Meox1, Tcf15`),
                        `Prog_Venous_pSHF_PHM` (`Foxf1, Osr1, Nr2f2, Aldh1a2, Tbx5`).
      - `Ectoderm` -> `Ecto_Neural_Tube` (`Sox2, Pax6, Olig2` vs `Epcam`),
                      `Ecto_Surface` (`Epcam, Tfap2a, Krt8, Krt18`).
      - Other coarse lineages (`Blood`, `Endoderm`, `NCC`, `EXEM`, `Macrophage`) keep their coarse label.
    """
    X = adata.X
    cts = adata.obs["celltype"].astype(str).values
    coarse = lineage.coarse(cts)
    g_idx = {g: i for i, g in enumerate(genes)}
    sub = coarse.astype(object).copy()

    # 1. CM subtypes (4 states)
    idx_cm = np.where(coarse == "CM")[0]
    if len(idx_cm) >= 20:
        Xc = X[idx_cm]
        z_vent = _gene_module_z(Xc, genes, g_idx, ("Myl2", "Myh7", "Irx4", "Hey2", "Myl3"))
        z_atr = _gene_module_z(Xc, genes, g_idx, ("Myh6", "Myl7", "Nr2f2", "Gja5")) - 0.5 * _gene_module_z(Xc, genes, g_idx, ("Myl2", "Myh7"))
        z_sv = _gene_module_z(Xc, genes, g_idx, ("Shox2", "Hcn4", "Tbx18", "Tbx3")) - 0.3 * _gene_module_z(Xc, genes, g_idx, ("Myl2", "Nppa"))
        z_canal = _gene_module_z(Xc, genes, g_idx, ("Isl1", "Rspo3", "Bmp2", "Vcan", "Has2")) - 0.3 * _gene_module_z(Xc, genes, g_idx, ("Nppa", "Myl2"))
        scores_cm = np.column_stack([z_vent, z_atr, z_sv, z_canal])
        names_cm = np.array(["CM_Vent_Working", "CM_Atrial", "CM_SV_Nodal", "CM_OFT_AVC_Canal"], dtype=object)
        sub[idx_cm] = names_cm[np.argmax(scores_cm, axis=1)]

    # 2. Endo subtypes (3 states)
    idx_en = np.where(coarse == "Endo")[0]
    if len(idx_en) >= 20:
        Xe = X[idx_en]
        # Note: use raw biological marker threshold + z-score so E8.5 doesn't artificially assign 33% VIC if VIC markers are low!
        vic_cols = [g_idx[g] for g in ("Twist1", "Sox9", "Postn", "Col1a1", "Msx1") if g in g_idx]
        ec_cols = [g_idx[g] for g in ("Cdh5", "Pecam1", "Tie1") if g in g_idx]
        bec_cols = [g_idx[g] for g in ("Cldn5", "Aplnr", "Fabp4", "Cd36", "Gja5") if g in g_idx]
        ch_cols = [g_idx[g] for g in ("Npr3", "Nfatc1", "Gata4") if g in g_idx]

        s_vic = np.asarray(Xe[:, vic_cols], dtype=np.float64).mean(1)
        s_ec = np.asarray(Xe[:, ec_cols], dtype=np.float64).mean(1)
        s_bec = np.asarray(Xe[:, bec_cols], dtype=np.float64).mean(1)
        s_ch = np.asarray(Xe[:, ch_cols], dtype=np.float64).mean(1)

        en_lbl = np.full(len(idx_en), "Endo_Chamber", dtype=object)
        is_vic = (s_vic > 0.45) & (s_vic > 0.65 * s_ec)
        is_bec = (~is_vic) & (s_bec > s_ch + 0.15) & (s_bec > 0.40)
        en_lbl[is_vic] = "Endo_Cushion_VIC"
        en_lbl[is_bec] = "Endo_Vascular_BEC"
        sub[idx_en] = en_lbl

    # 3. Epi subtypes (3 states)
    idx_ep = np.where(coarse == "Epi")[0]
    if len(idx_ep) >= 20:
        Xp = X[idx_ep]
        sh_cols = [g_idx[g] for g in ("Wt1", "Tbx18", "Upk3b", "Msln", "Aldh1a2") if g in g_idx]
        fb_cols = [g_idx[g] for g in ("Postn", "Col1a1", "Col3a1", "Tcf21", "Pdgfra") if g in g_idx]
        s_sh = np.asarray(Xp[:, sh_cols], dtype=np.float64).mean(1)
        s_fb = np.asarray(Xp[:, fb_cols], dtype=np.float64).mean(1)

        ep_lbl = np.full(len(idx_ep), "Epi_Pericardium", dtype=object)
        is_sheet = s_sh > 0.50
        is_epdc = (~is_sheet) & (s_fb > 0.85)
        ep_lbl[is_sheet] = "Epi_Sheet"
        ep_lbl[is_epdc] = "Epi_Mesenchyme_EPDC"
        sub[idx_ep] = ep_lbl

    # 4. Progenitor subtypes (2 states: Early aSHF/Somitic vs Venous pSHF/PHM)
    idx_pr = np.where(coarse == "Progenitor")[0]
    if len(idx_pr) >= 20:
        Xpr = X[idx_pr]
        z_early = _gene_module_z(Xpr, genes, g_idx, ("Isl1", "Fgf8", "Fgf10", "Tbx1", "Meox1", "Tcf15"))
        z_late_phm = _gene_module_z(Xpr, genes, g_idx, ("Foxf1", "Osr1", "Nr2f2", "Col3a1"))
        sub[idx_pr] = np.where(z_early > z_late_phm + 0.15, "Prog_Early_aSHF_Somitic", "Prog_Venous_pSHF_PHM")

    # 5. Ectoderm subtypes (2 states: Neural Tube vs Surface Ectoderm)
    idx_ec = np.where(coarse == "Ectoderm")[0]
    if len(idx_ec) >= 15:
        Xec = X[idx_ec]
        nt_cols = [g_idx[g] for g in ("Sox2", "Pax6", "Nes") if g in g_idx]
        se_cols = [g_idx[g] for g in ("Epcam", "Tfap2a", "Krt8", "Krt18") if g in g_idx]
        s_nt = np.asarray(Xec[:, nt_cols], dtype=np.float64).mean(1)
        s_se = np.asarray(Xec[:, se_cols], dtype=np.float64).mean(1)
        sub[idx_ec] = np.where(s_nt > s_se, "Ecto_Neural_Tube", "Ecto_Surface")

    return sub.astype(str)

def within_lineage_subtype_shares(coarse: np.ndarray, subtypes: np.ndarray) -> dict[str, dict[str, float]]:
    """Return `{lineage: {subtype: share_within_lineage}}`."""
    out: dict[str, dict[str, float]] = {}
    for L in np.unique(coarse):
        m = coarse == L
        u_s, c_s = np.unique(subtypes[m], return_counts=True)
        tot = float(c_s.sum())
        out[str(L)] = {str(s): float(c) / tot for s, c in zip(u_s, c_s)}
    return out

def comp_dissect_feulner_coda(
    f_stages: list[dict[str, float]],
    lam_feulner: float = 0.55,
    rho_prog: float = 0.28,
    rho_exem: float = 0.65,
    collar_floor: float = 0.025,
    rho_collar: float = 0.55,
    endo_epi_surge: float = 0.0,
    blood_high_damp: float = 0.0,
) -> dict[str, float]:
    """Unified 1/2/3-stage Dissection-Aware Whole-Heart Subcompositional CoDA:
      1. `Blood` frozen at `f_base['Blood']` (with optional gentle moderation ONLY when `Blood > 12%`,
         e.g. `E10.5 -> E12.5` where `15.3%` blood has orthochromatic RNA loss, `heart_E9.5_to_E14.5.md` §2).
      2. Excess-above-floor collar decay (`Endoderm`, `Ectoderm` overhang above `collar_floor=2.5%`
         decayed by `rho_collar=0.55`, sparing trace `<2.5%` populations!).
      3. Precursor differentiation into `Cardiac-4`: `EXEM` (`rho_exem=0.65`), `Progenitor` (`rho_prog=0.28`,
         calibrated to `Qiu CM` SHF depletion + persistent pharyngeal `PHM`).
      4. Pure `Feulner 2026` E14.5 whole-heart target (`40.1% CM : 30.3% Endo [incl. VIC] : 27.7% Epi : 1.9% Mac`,
         ZERO chamber-wall `Feng` bias!) via Aitchison geodesic interpolation (`lam_feulner`), plus optional
         pre-compaction morphogenetic tilt (`endo_epi_surge`, `heart_E9.5_to_E14.5.md` §1 & §6 Hyp 1, 4, 15).
      5. `NCC` anchored at `f_base['NCC']` (remains `1.5-4%` across `E8.5-E12.5`).
    """
    f_base = normalize_comp(f_stages[-1])
    out = dict(f_base)
    ext_p = external_allowed_count_priors()
    p_fl = dict(ext_p["feulner_cardiac4"])

    # Optional pre-compaction EndoMT/epicardial surge multiplier on target prior (`heart_E9.5_to_E14.5.md` Hyp 1, 4, 15)
    if abs(endo_epi_surge) > 1e-8:
        p_fl = {
            "CM": p_fl["CM"] * float(np.exp(-0.50 * endo_epi_surge)),
            "Endo": p_fl["Endo"] * float(np.exp(+0.45 * endo_epi_surge)),
            "Epi": p_fl["Epi"] * float(np.exp(+0.25 * endo_epi_surge)),
            "Macrophage": p_fl["Macrophage"] * float(np.exp(+0.20 * endo_epi_surge)),
        }

    # 1. Blood anchor (optional mild moderation only when >12%)
    freed_to_card = 0.0
    if blood_high_damp > 0.0 and out["Blood"] > 0.12:
        cut_b = (out["Blood"] - 0.10) * blood_high_damp
        out["Blood"] -= cut_b
        freed_to_card += cut_b
    b_sh = out["Blood"]

    # 2. Excess-above-floor collar decay
    for k in COLLAR_LINEAGES:
        excess = max(out[k] - collar_floor, 0.0)
        cut = rho_collar * excess
        out[k] -= cut
        freed_to_card += cut

    # 3. Precursor differentiation into Cardiac-4
    for k, rho in (("EXEM", rho_exem), ("Progenitor", rho_prog)):
        cut = out[k] * rho
        out[k] -= cut
        freed_to_card += cut

    # 4. Subcompositional Aitchison geodesic closure inside present Cardiac-4 lineages
    present_c4 = [k for k in CARDIAC_CORE if out[k] > 1e-6]
    if present_c4:
        cur_m = sum(out[k] for k in present_c4)
        new_m = cur_m + freed_to_card
        p_cur = {k: out[k] / cur_m for k in present_c4}
        s_t = sum(p_fl[k] for k in present_c4)
        p_tgt = {k: p_fl[k] / s_t for k in present_c4}

        p_new = {k: (p_cur[k] ** (1.0 - lam_feulner)) * (p_tgt[k] ** lam_feulner) for k in present_c4}

        # If >=2 stages exist AND subcompositional log-ratio moved in the SAME direction as Feulner,
        # allow a mild 15% concordant subcompositional velocity reinforcement (zero when opposed!)
        if len(f_stages) >= 2:
            f_prev = normalize_comp(f_stages[-2])
            s_prev = sum(max(f_prev[k], 1e-4) for k in present_c4)
            p_prev = {k: max(f_prev[k], 1e-4) / s_prev for k in present_c4}
            for k in present_c4:
                d_hist = float(np.log((p_cur[k] + 1e-3) / (p_prev[k] + 1e-3)))
                d_prior = float(np.log((p_tgt[k] + 1e-3) / (p_cur[k] + 1e-3)))
                if d_hist * d_prior > 0:
                    p_new[k] *= float(np.clip(np.exp(0.15 * d_hist), 0.80, 1.25))

        s_n = sum(p_new.values())
        for k in present_c4:
            out[k] = new_m * (p_new[k] / s_n)

    out["Blood"] = b_sh
    return normalize_comp(out)

def comp_morphogenetic_feulner_coda(
    adata_base: ad.AnnData,
    genes: list[str],
    f_stages: list[dict[str, float]],
    lam_feulner: float = 0.58,
    rho_prog: float = 0.28,
    rho_exem: float = 0.65,
    collar_floor: float = 0.025,
    rho_collar: float = 0.55,
    surge_scale: float = 0.70,
    blood_high_damp: float = 0.30,
) -> dict[str, float]:
    """State-Aware Morphogenetic Whole-Heart CoDA (zero stage hardcoding, zero truth):
      - Measures on `adata_base` alone whether AV/OFT cushion cellularization (`Endo_Cushion_VIC` share
        inside `Endo`, vs `Feulner E14.5`'s `40.0%` mature equilibrium) has already completed:
          * At `E8.5` (`VIC/Endo = 0.4%`) and `E9.5` (`VIC/Endo = 12.5%`), cushions are unpopulated,
            so `unread_endomt > 0` activates the pre-compaction EndoMT/epicardial surge (`heart_E9.5_to_E14.5.md`
            §1, Hyp 1, 4, 15; scaled by `c4_share` so nascent `34%` `E8.5` heart tube does not overshoot).
          * At `E10.5` (`VIC/Endo = 40.4% >= 40.0%`), cushions are already populated (`unread_endomt = 0.0`),
            so the surge turns off automatically and `Cardiac-4` relaxes along the Aitchison geodesic
            toward `Feulner E14.5` whole-heart (`40.1% CM : 30.2% Endo : 27.7% Epi : 2.0% Mac`) as
            compact ventricular wall proliferation (`E11.5-E14.0`) proceeds!
    """
    sub_b = assign_harmonized_subtypes(adata_base, genes)
    coarse_b = lineage.coarse(adata_base.obs["celltype"].astype(str).values)
    sh_b = within_lineage_subtype_shares(coarse_b, sub_b)
    vic_frac = float(sh_b.get("Endo", {}).get("Endo_Cushion_VIC", 0.0))

    ext_p = external_allowed_count_priors()
    fl_vic_eq = float(ext_p["feulner_endo_sub"]["Endo_Cushion_VIC"])  # ~0.400
    unread_endomt = max(fl_vic_eq - vic_frac, 0.0) / max(fl_vic_eq, 1e-4)

    f_base = normalize_comp(f_stages[-1])
    c4_share = sum(f_base[k] for k in CARDIAC_CORE)
    # Scale surge by `min(c4_share / 0.55, 1.0)` so early heart tube (`c4=0.34` at E8.5) doesn't under-predict CM
    eff_surge = surge_scale * unread_endomt * min(c4_share / 0.55, 1.0)

    return comp_dissect_feulner_coda(
        f_stages=f_stages,
        lam_feulner=lam_feulner,
        rho_prog=rho_prog,
        rho_exem=rho_exem,
        collar_floor=collar_floor,
        rho_collar=rho_collar,
        endo_epi_surge=eff_surge,
        blood_high_damp=blood_high_damp,
    )
