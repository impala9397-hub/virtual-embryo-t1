"""Step 4: renormalise every cell to 10,000 total counts (the submission format)."""
from __future__ import annotations
import numpy as np


def renorm(X):
    """log1p values -> back to counts -> scale every cell to 10,000 -> log1p again."""
    c = np.expm1(X.astype(np.float64))
    return np.log1p(c * (1e4 / np.maximum(c.sum(1, keepdims=True), 1e-9))).astype(np.float32)
