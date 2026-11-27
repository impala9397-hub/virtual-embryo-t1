"""Draw results/public_sample_check.png from results/public_sample_check.json.
Run: uv run --with matplotlib python demo/plot_public_check.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
rows = json.loads((root / "results/public_sample_check.json").read_text())["rows"]
alphas = sorted({r["alpha"] for r in rows if r["method"] != "copy_last"})
colors = {"add": "#b6bcc6", "switch": "#1f5f8b"}
labels = {"add": "add the shift to every cell", "switch": "switch genes on/off (this repo)"}
plt.rcParams.update({"font.size": 15})
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
for ax, (metric, title) in zip(axes, (("mmd_u", "MMD to held-out real cells"), ("variogram", "Variogram error"))):
    floor = [r[metric] for r in rows if r["method"] == "copy_last"]
    ax.axhline(np.mean(floor), color="#525252", ls="--", lw=1.5, label="no shift (source cells as they are)")
    for i, m in enumerate(("add", "switch")):
        mean = [np.mean([r[metric] for r in rows if r["method"] == m and r["alpha"] == a]) for a in alphas]
        sd = [np.std([r[metric] for r in rows if r["method"] == m and r["alpha"] == a]) for a in alphas]
        ax.bar(np.arange(len(alphas)) + (i - 0.5) * 0.36, mean, 0.34, yerr=sd, capsize=4, color=colors[m], label=labels[m])
    ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
    ax.set_xlabel("fraction of the shift applied")
    ax.set_title(title + "  (lower is better)", fontsize=15)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylim(0.09, 0.136)
axes[0].legend(frameon=False, loc="upper left", fontsize=14)
fig.suptitle("Same target mean, two ways to write it into 150 real cells (official scorer, 10 splits)", fontsize=15)
fig.tight_layout()
fig.savefig(root / "results/public_sample_check.png", dpi=150)
