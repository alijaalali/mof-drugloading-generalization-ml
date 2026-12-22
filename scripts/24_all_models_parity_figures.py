"""Parity figures (measured vs. predicted) for every one of the 26
benchmarked model families, both endpoints, under the source-held-out
protocol.
"""
import sys
import os

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import ENDPOINT_LABELS, MODEL_LABELS, load_json, savefig

ENDPOINTS = ["loading_capacity", "cell_viability"]

MODEL_ORDER = [
    "XGBoost", "LightGBM", "CatBoost",
    "KNN", "SVR_RBF", "SVR_Linear", "KernelRidge_RBF", "GaussianProcess",
    "OLS", "Ridge", "Lasso", "ElasticNet", "BayesianRidge", "PLS",
    "Plain_ANN", "Residual_MLP", "ChebyKAN_lite", "Deep_Ensemble",
    "MCDropout_BNN", "Heteroscedastic_NN",
    "DecisionTree", "RandomForest", "ExtraTrees", "GradientBoosting",
    "AdaBoost", "Bagging",
]

POINT_COLOR = "black"


def fig_all_models_parity(ep):
    d = load_json(f"{ep}_all_models_parity.json")
    y_true = np.asarray(d["y_true"], dtype=float)
    models = [m for m in MODEL_ORDER if m in d]
    n = len(models)
    ncols = 5
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows))
    axes = np.asarray(axes).reshape(-1)
    lo, hi = 0.0, max(y_true.max(), 1.0) * 1.05
    for i, mname in enumerate(models):
        ax = axes[i]
        y_pred = np.asarray(d[mname], dtype=float)
        resid = y_true - y_pred
        tss = np.sum((y_true - y_true.mean()) ** 2)
        r2 = 1 - np.sum(resid ** 2) / tss if tss > 0 else float("nan")
        hi_m = max(hi, y_pred.max() * 1.05) if len(y_pred) else hi
        ax.scatter(y_true, y_pred, s=28, alpha=0.75, color=POINT_COLOR,
                   edgecolor="black", linewidth=0.3)
        ax.plot([lo, hi_m], [lo, hi_m], color="gray", ls="--", lw=1)
        ax.set_title(f"{MODEL_LABELS.get(mname, mname)}\n" + r"$R^2=$" + f"{r2:.2f}",
                     fontsize=10.5)
        ax.set_xlim(lo, hi_m)
        ax.set_ylim(lo, hi_m)
    for j in range(n, len(axes)):
        axes[j].axis("off")
    fig.suptitle(f"{ENDPOINT_LABELS[ep]}: measured (x) vs. predicted (y), source-held-out",
                 fontsize=14, y=1.0)
    fig.tight_layout()
    savefig(fig, f"fig_all_models_parity_{ep}.png")


if __name__ == "__main__":
    for ep in ENDPOINTS:
        fig_all_models_parity(ep)
