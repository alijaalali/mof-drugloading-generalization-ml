"""Test model robustness to calibrated feature noise, and compare accuracy between thinly and well-represented source-publication clusters.
"""
import sys
import os
import json
from collections import Counter
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import build_loading_capacity_xy, build_cell_viability_xy
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler


def metric_battery(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    resid = y_true - y_pred
    tss = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - np.sum(resid ** 2) / tss if tss > 0 else float("nan")
    return {"n": len(y_true), "MAE": float(np.mean(np.abs(resid))), "R2": float(r2)}


def robustness_curve(X, y, noise_fracs=(0.0, 0.05, 0.1, 0.2, 0.4)):
    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    n_test = max(1, int(round(len(y) * 0.2)))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    Xtr, Xte = X[train_idx], X[test_idx]
    ytr, yte = y[train_idx], y[test_idx]
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=0, n_jobs=-1).fit(Xtr_s, ytr)
    feat_std = Xtr.std(axis=0)

    curve = {}
    for frac in noise_fracs:
        noisy_Xte = Xte + rng.normal(0, frac * feat_std, size=Xte.shape)
        Xte_s = scaler.transform(noisy_Xte)
        pred = model.predict(Xte_s)
        curve[frac] = metric_battery(yte, pred)
    return curve


def subgroup_by_cluster_size(X, y, sources):
    X, y = np.asarray(X, float), np.asarray(y, float)
    counts = Counter(sources)
    thin_mask = np.array([counts[s] <= 2 for s in sources])
    thick_mask = ~thin_mask
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    n_test = max(1, int(round(len(y) * 0.2)))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    Xtr, ytr = X[train_idx], y[train_idx]
    scaler = StandardScaler().fit(Xtr)
    model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=0, n_jobs=-1).fit(
        scaler.transform(Xtr), ytr)

    out = {}
    for label, mask in [("thin_source_<=2_rows", thin_mask), ("thick_source_>2_rows", thick_mask)]:
        test_sub = np.array([i for i in test_idx if mask[i]])
        if len(test_sub) < 3:
            out[label] = {"skipped": "too few test rows", "n": int(len(test_sub))}
            continue
        pred = model.predict(scaler.transform(X[test_sub]))
        out[label] = metric_battery(y[test_sub], pred)
    return out


def subgroup_by_metal(X, y, cols, prefix="metal_"):
    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    n_test = max(1, int(round(len(y) * 0.2)))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    Xtr, ytr = X[train_idx], y[train_idx]
    scaler = StandardScaler().fit(Xtr)
    model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=0, n_jobs=-1).fit(
        scaler.transform(Xtr), ytr)
    metal_idx = {c.replace(prefix, ""): i for i, c in enumerate(cols) if c.startswith(prefix)}

    out = {}
    for metal, mi in metal_idx.items():
        test_sub = np.array([i for i in test_idx if X[i, mi] == 1])
        if len(test_sub) < 3:
            continue
        pred = model.predict(scaler.transform(X[test_sub]))
        out[metal] = metric_battery(y[test_sub], pred)
    return out


def run(name, cols, X, y, sources, out_path):
    results = {
        "robustness_noise_curve": robustness_curve(X, y),
        "subgroup_by_source_cluster_size": subgroup_by_cluster_size(X, y, sources),
        "subgroup_by_metal": subgroup_by_metal(X, y, cols),
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"{name} -> {out_path}")
    print("  robustness:", {k: v["R2"] for k, v in results["robustness_noise_curve"].items()})
    print("  cluster-size subgroup:", results["subgroup_by_source_cluster_size"])


if __name__ == "__main__":
    lc_cols, lc_X, lc_y, lc_sources = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    cv_cols, cv_X, cv_y, cv_sources = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    run("Loading capacity", lc_cols, lc_X, lc_y, lc_sources,
        "data/loading_capacity_robustness_subgroups.json")
    run("Cell viability", cv_cols, cv_X, cv_y, cv_sources,
        "data/cell_viability_robustness_subgroups.json")
