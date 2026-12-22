"""Test whether three uncertainty-quantification methods (deep ensemble, Monte Carlo dropout, Gaussian process) are calibrated and useful, under both an easy and a harder validation protocol.
"""
import sys
import os
import json
import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import build_loading_capacity_xy, build_cell_viability_xy
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

import importlib
bench = importlib.import_module("05_full_model_benchmark")


def coverage_and_usefulness(y_true, y_pred, y_std, z=1.959963984540054):
    y_true, y_pred, y_std = (np.asarray(a, float) for a in (y_true, y_pred, y_std))
    y_std = np.maximum(y_std, 1e-12)
    lo, hi = y_pred - z * y_std, y_pred + z * y_std
    coverage = float(np.mean((y_true >= lo) & (y_true <= hi)))
    abs_err = np.abs(y_true - y_pred)
    rho = float(spearmanr(y_std, abs_err).statistic) if len(y_true) >= 3 else float("nan")
    return {"empirical_coverage_at_nominal_95pct": coverage,
            "spearman_uncertainty_vs_abs_error": rho, "n": len(y_true)}


def gp_predict_with_std(X_train, y_train, X_test):
    gp = GaussianProcessRegressor(
        kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0),
        normalize_y=True, random_state=0)
    gp.fit(X_train, y_train)
    mean, std = gp.predict(X_test, return_std=True)
    return mean, std


def run_protocol(name, X, y, sources, protocol, n_boot=60, seed0=0):
    X, y = np.asarray(X, float), np.asarray(y, float)
    y_scale = max(np.std(y), 1e-6)

    collected = {"Deep_Ensemble": {"pred": [], "true": [], "std": []},
                 "MCDropout_BNN": {"pred": [], "true": [], "std": []},
                 "GaussianProcess": {"pred": [], "true": [], "std": []}}

    if protocol == "random":
        splits = []
        n = len(y)
        for b in range(n_boot):
            rng = np.random.default_rng(seed0 + b)
            idx = rng.permutation(n)
            n_test = max(1, int(round(n * 0.2)))
            splits.append((idx[n_test:], idx[:n_test]))
    else:
        splits = list(bench.source_held_out_bootstrap(X, y, sources, n_boot=n_boot, seed0=seed0 + 1000))

    for train_idx, test_idx in splits:
        if len(train_idx) < 10 or len(test_idx) == 0:
            continue
        scaler = StandardScaler().fit(X[train_idx])
        Xtr_s, Xte_s = scaler.transform(X[train_idx]), scaler.transform(X[test_idx])
        ytr, yte = y[train_idx], y[test_idx]

        try:
            pred, std = bench.nn_predict("Deep_Ensemble", X.shape[1], Xtr_s, ytr, Xte_s, y_scale)
            collected["Deep_Ensemble"]["pred"].extend(pred.tolist())
            collected["Deep_Ensemble"]["true"].extend(yte.tolist())
            collected["Deep_Ensemble"]["std"].extend(std.tolist())
        except Exception:
            pass

        try:
            pred, std = bench.nn_predict("MCDropout_BNN", X.shape[1], Xtr_s, ytr, Xte_s, y_scale)
            collected["MCDropout_BNN"]["pred"].extend(pred.tolist())
            collected["MCDropout_BNN"]["true"].extend(yte.tolist())
            collected["MCDropout_BNN"]["std"].extend(std.tolist())
        except Exception:
            pass

        try:
            mean, std = gp_predict_with_std(Xtr_s, ytr, Xte_s)
            collected["GaussianProcess"]["pred"].extend(mean.tolist())
            collected["GaussianProcess"]["true"].extend(yte.tolist())
            collected["GaussianProcess"]["std"].extend(std.tolist())
        except Exception:
            pass

    results = {}
    for method, d in collected.items():
        if len(d["true"]) >= 5:
            results[method] = coverage_and_usefulness(d["true"], d["pred"], d["std"])
        else:
            results[method] = {"error": "too few collected points"}
    return results


def run(name, X, y, sources, out_path):
    results = {
        "random_split": run_protocol(name, X, y, sources, "random"),
        "source_held_out": run_protocol(name, X, y, sources, "source_held_out"),
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"{name} -> {out_path}")
    for proto in ("random_split", "source_held_out"):
        print(f"  {proto}:")
        for method, r in results[proto].items():
            print(f"    {method}: {r}")


if __name__ == "__main__":
    lc_cols, lc_X, lc_y, lc_sources = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    cv_cols, cv_X, cv_y, cv_sources = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    run("Loading capacity", lc_X, lc_y, lc_sources,
        "data/loading_capacity_uncertainty_calibration.json")
    run("Cell viability", cv_X, cv_y, cv_sources,
        "data/cell_viability_uncertainty_calibration.json")
