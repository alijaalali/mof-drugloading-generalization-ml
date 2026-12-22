"""Learning-curve figure for every one of the 26 benchmarked model
families, both endpoints, with one uniquely colored line per model and a
complete legend.
"""
import sys
import os

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import ENDPOINT_LABELS, MODEL_LABELS, load_json, savefig

ENDPOINTS = ["loading_capacity", "cell_viability"]

PALETTE = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("Dark2").colors)[:6]
MODEL_COLORS = {m: PALETTE[i] for i, m in enumerate(MODEL_LABELS.keys())}


def fig_all_models_learning_curve():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, ep in zip(axes, ENDPOINTS):
        d = load_json(f"{ep}_all_models_learning_curve.json")
        for mname in MODEL_LABELS.keys():
            if mname not in d:
                continue
            keys_sorted = sorted(d[mname].keys(), key=float)
            x = [float(k) * 100 for k in keys_sorted]
            r2 = [d[mname][k]["mean_R2"] for k in keys_sorted]
            ax.plot(x, r2, color=MODEL_COLORS[mname], lw=1.4, alpha=0.9)
        ax.axhline(0, color="black", lw=0.7, ls=":")
        ax.set_xlabel("Training-set fraction used (%)")
        ax.set_ylabel("R-squared (source-held-out)")
        ax.set_title(ENDPOINT_LABELS[ep])

    handles = [Line2D([0], [0], color=MODEL_COLORS[m], lw=2) for m in MODEL_LABELS.keys()]
    labels = list(MODEL_LABELS.values())
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.32),
               ncol=5, fontsize=8.2, frameon=False, handlelength=1.6,
               columnspacing=1.1, labelspacing=0.6)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    savefig(fig, "fig_all_models_learning_curve.png")


if __name__ == "__main__":
    fig_all_models_learning_curve()
