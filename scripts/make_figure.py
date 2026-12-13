"""scripts/make_figure.py -- regenerate fig/benchmark_auc.png from bundled data.

Run from the repo root:
    python scripts/make_figure.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    with open(os.path.join(ROOT, "bfly", name), encoding="utf-8") as f:
        return json.load(f)


def panel(ax, summ, n_label, n_seeds, ymin, ymax):
    tags = ("layerwise", "joint", "classical_mlp")
    labels = ("layerwise", "joint", "classical MLP")
    colors = ("#1f77b4", "#59a0d8", "#b8b8b8")
    w = 0.26
    xs = np.arange(2)
    for i, (tag, lab, c) in enumerate(zip(tags, labels, colors)):
        for j, key in enumerate(("j7", "j11")):
            d = summ[key][tag]
            x = j + (i - 1) * w
            ax.bar(x, d["mean"], w, yerr=d["std"], color=c, capsize=3,
                   label=lab if j == 0 else None)
            ax.text(x, d["mean"] + d["std"] + 0.012, f"{d['mean']:.4f}",
                    ha="center", fontsize=7)
    ax.set_xticks(xs)
    ax.set_xticklabels([
        f"j=7 (serum_creatinine)\n{n_label}, {n_seeds} seeds",
        f"j=11 (time)\n{n_label}, {n_seeds} seeds",
    ])
    ax.set_ylim(ymin, ymax)
    ax.set_ylabel("downstream AUC")
    ax.grid(axis="y", alpha=0.3)


def main():
    n8 = load("benchmark_n8_summary.json")
    n16 = load("benchmark_n16_summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    panel(axes[0], n8, "n=8", 10, 0.55, 0.75)
    panel(axes[1], n16, "n=16", 3, 0.55, 0.75)
    axes[0].set_title("n=8: 10 seeds")
    axes[1].set_title("n=16: 3 seeds")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Butterfly reproduction: imputation AUC vs classical MLP "
                 "(mean ± std across seeds)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(ROOT, "fig")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "benchmark_auc.png"), dpi=150)
    print("wrote fig/benchmark_auc.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
