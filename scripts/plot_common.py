"""Shared plotting helpers: consistent labels, colors, and multi-panel figure layouts.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.grid": False,
})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FIGDIR = os.path.join(ROOT, "figures")
TABDIR = os.path.join(ROOT, "tables")
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(TABDIR, exist_ok=True)

ENDPOINT_LABELS = {"loading_capacity": "Drug loading capacity",
                    "cell_viability": "Cell viability"}
ENDPOINT_COLORS = {"loading_capacity": "#2166ac", "cell_viability": "#b2182b"}

PROTOCOL_LABELS = {"random": "Random split", "duplicate_safe": "Duplicate-safe split",
                    "source_held_out": "Source-held-out split"}
PROTOCOL_COLORS = {"random": "#999999", "duplicate_safe": "#fdae61",
                    "source_held_out": "#2166ac"}

MODEL_CATEGORY = {
    "OLS": "Linear", "Ridge": "Linear", "Lasso": "Linear", "ElasticNet": "Linear",
    "BayesianRidge": "Linear", "PLS": "Linear",
    "KNN": "Kernel", "SVR_RBF": "Kernel", "SVR_Linear": "Kernel",
    "KernelRidge_RBF": "Kernel", "GaussianProcess": "Kernel",
    "DecisionTree": "Tree or ensemble", "RandomForest": "Tree or ensemble",
    "ExtraTrees": "Tree or ensemble", "GradientBoosting": "Tree or ensemble",
    "AdaBoost": "Tree or ensemble", "Bagging": "Tree or ensemble",
    "XGBoost": "Boosting", "LightGBM": "Boosting", "CatBoost": "Boosting",
    "Plain_ANN": "Neural network", "Residual_MLP": "Neural network",
    "ChebyKAN_lite": "Neural network", "Deep_Ensemble": "Neural network",
    "MCDropout_BNN": "Neural network", "Heteroscedastic_NN": "Neural network",
}
CATEGORY_COLORS = {"Linear": "#8da0cb", "Kernel": "#66c2a5", "Tree or ensemble": "#fc8d62",
                    "Boosting": "#e78ac3", "Neural network": "#a6d854"}
CATEGORY_MARKERS = {"Linear": "o", "Kernel": "D", "Tree or ensemble": "s",
                     "Boosting": "^", "Neural network": "P"}

MODEL_LABELS = {
    "OLS": "Ordinary Least Squares", "Ridge": "Ridge", "Lasso": "Lasso",
    "ElasticNet": "Elastic Net", "BayesianRidge": "Bayesian Ridge",
    "PLS": "Partial Least Squares", "KNN": "k-Nearest Neighbors",
    "SVR_RBF": "SVR (RBF)", "SVR_Linear": "SVR (linear)",
    "KernelRidge_RBF": "Kernel Ridge", "GaussianProcess": "Gaussian Process",
    "DecisionTree": "Decision Tree", "RandomForest": "Random Forest",
    "ExtraTrees": "Extra Trees", "GradientBoosting": "Gradient Boosting",
    "AdaBoost": "AdaBoost", "Bagging": "Bagging", "XGBoost": "XGBoost",
    "LightGBM": "LightGBM", "CatBoost": "CatBoost", "Plain_ANN": "ANN (plain)",
    "Residual_MLP": "Residual MLP", "ChebyKAN_lite": "ChebyKAN-lite",
    "Deep_Ensemble": "Deep Ensemble", "MCDropout_BNN": "MC-Dropout BNN",
    "Heteroscedastic_NN": "Heteroscedastic NN",
}


def clean(name):
    """Make any internal column/feature name presentable with no
    underscores and sensible capitalization."""
    s = (name.replace("metal_", "Metal ").replace("ligand_", "Ligand: ")
         .replace("funcgroup_", "Functional group: ").replace("cellline_", "Cell line: ")
         .replace("fp_bit", "Fingerprint bit "))
    s = s.replace("_", " ")
    return s


def model_label(m):
    return MODEL_LABELS.get(m, m.replace("_", " "))


def endpoint_label(e):
    return ENDPOINT_LABELS.get(e, e.replace("_", " ").title())


def protocol_label(p):
    return PROTOCOL_LABELS.get(p, p.replace("_", " ").title())


def savefig(fig, name, directory=FIGDIR):
    path = os.path.join(directory, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def load_json(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def panel_grid(fig, n):
    """n panels, 2x1 for n=2, 2x2 for n=4, two-per-row otherwise, with an
    odd final panel centered in its own last row."""
    if n == 1:
        return [fig.subplots(1, 1)]
    if n == 2:
        return list(np.asarray(fig.subplots(2, 1)).reshape(-1))
    if n % 2 == 0:
        rows = n // 2
        axes = fig.subplots(rows, 2)
        return list(np.array(axes).reshape(-1))
    rows = n // 2 + 1
    gs = fig.add_gridspec(rows, 4)
    axes = []
    for i in range(n - 1):
        r, c = divmod(i, 2)
        axes.append(fig.add_subplot(gs[r, c * 2:c * 2 + 2]))
    axes.append(fig.add_subplot(gs[rows - 1, 1:3]))
    return axes
