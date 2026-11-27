"""Data locations, gene panels, writing a submission file.

The data folder is not in Git (unpublished challenge data). Set VEC_DATA_DIR to point somewhere else."""
from __future__ import annotations
import json, os
from pathlib import Path
import anndata as ad
import numpy as np
import scipy.sparse as sp

DATA = Path(os.environ.get("VEC_DATA_DIR", "data"))
PANELS = DATA / "panels"
BOARD_FILE = lambda board: board.replace(":", "__")
FENG = DATA / "external" / "feng2022" / "feng2022_allowed.h5ad"   # Feng 2022, allowed stages only


def panel(board: str) -> list[str]:
    return (PANELS / f"{BOARD_FILE(board)}.genes.txt").read_text().split()

def board_spec(board: str) -> dict:
    return json.loads((PANELS / "index.json").read_text())[board]

def write(path: Path, X: np.ndarray, genes: list[str], board: str, coords=None) -> dict:
    spec = board_spec(board)
    assert list(genes) == panel(board), "gene order must equal the board panel"
    assert X.dtype == np.float32 and X.ndim == 2 and X.shape[1] == spec["n_genes"]
    assert np.isfinite(X).all() and (X >= 0).all()
    assert spec["min_cells"] <= X.shape[0] <= spec["max_cells"], (X.shape[0], spec["min_cells"], spec["max_cells"])
    out = ad.AnnData(X=sp.csr_matrix(X) if (X == 0).mean() > 0.5 else X)
    out.var_names = genes
    out.obs_names = [f"c{i}" for i in range(X.shape[0])]
    if spec["needs_coords"]:
        assert coords is not None and coords.shape == (X.shape[0], 3) and np.isfinite(coords).all()
        out.obsm["spatial_3D"] = np.asarray(coords, np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(path, compression="gzip")
    return {"file": str(path), "board": board, "cells": int(X.shape[0]), "genes": int(X.shape[1]),
            "MB": round(path.stat().st_size / 1e6, 1)}