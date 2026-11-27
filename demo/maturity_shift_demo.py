"""Illustration on made-up data (about 5 seconds): the two ideas behind step 3 of the pipeline.

Problem  From E10.5 cells alone, build the cell population two days later (E12.5). The truth is hidden.
Idea 1   Within one cell type, some cells are less mature and some more. That difference is a clue to the
         direction of growth. A second clue is a maturity axis from external, later-stage data. Each clue is
         unreliable alone, so they are mixed.
Idea 2   The mean is moved by switching genes on and off in real cells, not by adding a value to every cell.

Run: uv run python demo/maturity_shift_demo.py
No challenge data is used. Everything below is random, and the world is built to match our assumptions,
so this is an illustration and not evidence. The check on real cells is demo/public_sample_check.py.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vec_t1.realize import retarget_mean          # the same function the pipeline uses

N_CELLS, N_GENES, DEPTH = 600, 80, 120
DAYS = 0.6        # how much more mature the truth is than the source (maturity units); larger than the spread within one day (0 to 0.4)
ALPHA = 0.75      # shift strength (same value as c7)


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def make_world(seed):
    """One made-up world: source cells (E10.5), hidden truth (E12.5), external maturity axis."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1.2, N_GENES)
    program = np.where(rng.random(N_GENES) < 0.3, rng.normal(0, 1.5, N_GENES), 0.0)       # genes that change with maturity (30%)
    cycle_program = np.where(rng.random(N_GENES) < 0.3, rng.normal(0, 1.5, N_GENES), 0.0)  # cell cycle: goes up and down, not a growth direction

    def cells(maturity, cycle):
        rate = np.exp(base + maturity[:, None] * program + cycle[:, None] * cycle_program)
        counts = rng.poisson(DEPTH * rate / rate.sum(1, keepdims=True))
        return np.log1p(counts / np.maximum(counts.sum(1, keepdims=True), 1) * 1e4).astype(np.float32)

    m_now = rng.uniform(0, 0.4, N_CELLS)
    X_now = cells(m_now, rng.uniform(0, 1, N_CELLS))
    X_true = cells(m_now + DAYS, rng.uniform(0, 1, N_CELLS))
    external_axis = program + 0.5 * cycle_program + rng.normal(0, 0.8, N_GENES)        # another experiment: noisy, with some cell cycle mixed in
    return X_now, X_true, external_axis


def directions(X, external_axis):
    """Maturity score z, then the candidate directions. All are scaled to the length of 'most mature 30% - mean'."""
    z = (X - X.mean(0)) @ unit(external_axis)                      # how far each cell lies along the external axis
    z = (z - z.mean()) / z.std()
    tail = X[z >= np.quantile(z, 0.70)].mean(0) - X.mean(0)         # most mature 30% - mean
    slope = (X * z[:, None]).mean(0)                                # expression change as maturity rises (z has mean 0, sd 1)
    size = np.linalg.norm(tail)
    return {"within-type slope only": size * unit(slope),
            "external axis only": size * unit(external_axis),
            "slope + external axis": size * unit(unit(slope) + unit(external_axis))}


# 1. Compare the directions in five random worlds
print("Agreement with the true change (1 = same direction, 0 = unrelated)")
rows = {}
for seed in range(5):
    X_now, X_true, ext = make_world(seed)
    true_change = X_true.mean(0) - X_now.mean(0)
    for name, d in directions(X_now, ext).items():
        rows.setdefault(name, []).append(float(unit(d) @ unit(true_change)))
print(f"{'direction':24s}" + "".join(f" world{s}" for s in range(5)) + "    mean")
for name, v in rows.items():
    print(f"{name:24s}" + "".join(f"  {x:5.2f}" for x in v) + f"   {np.mean(v):5.2f}")
print("Neither clue wins every time. The mix has the highest mean.\n")


# 2. Writing the shift into cells: switch genes on and off instead of adding
X_now, X_true, ext = make_world(0)
d = directions(X_now, ext)["slope + external axis"]
target = np.clip(X_now.mean(0) + ALPHA * d, 0, None)              # target mean = current mean + 0.75 x direction
added = np.clip(X_now + ALPHA * d, 0, None)                       # the same value added to every cell
switched = retarget_mean(X_now, target, seed=0)                   # genes switched on and off in real cells
print(f"{'':22s} {'mean error vs truth':>20s} {'zero fraction':>14s}")
for name, M in (("no shift", X_now), ("add to every cell", added), ("switch on/off", switched), ("truth", X_true)):
    print(f"{name:22s} {np.linalg.norm(M.mean(0) - X_true.mean(0)):20.2f} {(M == 0).mean():14.2f}")
print("Both move the mean towards the truth. Only switching keeps the mostly-zero shape of real cells.")
