"""Map fine cell type names to nine coarse lineages."""
from __future__ import annotations
import numpy as np


RULES = [("Blood", ("Blood",)), ("Macrophage", ("Macrophage",)), ("CM", ("-CM",)),
         ("Endo", ("Endocardium", "Endothelium", "BEC", "VIC")), ("Epi", ("Epicardium", "Proepicardium", "Pericardium", "ST")),
         ("Progenitor", ("SHF", "PHM", "JCF", "Paraxial")), ("Endoderm", ("Foregut", "Hepatocyte", "Gut", "Epithelium")),
         ("Ectoderm", ("Ectoderm", "Neural Tube")), ("NCC", ("NCC",)), ("EXEM", ("EXEM",))]

def coarse(labels) -> np.ndarray:
    out = []
    for l in labels:
        for name, keys in RULES:
            if any(k in l for k in keys): out.append(name); break
        else: out.append("Other")
    return np.array(out)

def fractions(labels) -> dict:
    c = coarse(labels); u, n = np.unique(c, return_counts=True); return dict(zip(u, n / n.sum()))
