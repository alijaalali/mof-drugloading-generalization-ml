"""Run a bootstrap bias-variance decomposition, a hyperparameter sensitivity sweep, and an accuracy-versus-training-time Pareto frontier analysis across all benchmarked models.
"""
import sys
import os
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import build_loading_capacity_xy, build_cell_viability_xy
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

import importlib
bench = importlib.import_module("05_full_model_benchmark")


def bias_variance_decomposition(X, y, n_boot=100, test_frac=0.2):
    """Standard bootstrap bias^2/variance decomposition: resample the
    TRAINING set with replacement n_boot times, fit, predict on one
    fixed held-out test set each time, then decompose the average
    squared error into bias^2 + variance (+ irreducible noise, folded
    into the residual)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    Xtr0, Xte, ytr0, yte = train_test_split(X, y, test_size=test_frac, random_state=0)
    scaler = StandardScaler().fit(Xtr0)
    Xte_s = scaler.transform(Xte)

    preds = []
    rng = np.random.default_rng(0)
    for b in range(n_boot):
        boot_idx = rng.integers(0, len(Xtr0), len(Xtr0))
        Xb, yb = Xtr0[boot_idx], ytr0[boot_idx]
        sb = StandardScaler().fit(Xb)
        model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=b, n_jobs=-1)
        model.fit(sb.transform(Xb), yb)
        preds.append(model.predict(sb.transform(Xte)))
    preds = np.array(preds)  # (n_boot, n_test)

    mean_pred = preds.mean(axis=0)
    bias2 = np.mean((mean_pred - yte) ** 2)
    variance = np.mean(preds.var(axis=0))
    avg_sq_error = np.mean((preds - yte[None, :]) ** 2)
    return {"bias_squared": float(bias2), "variance": float(variance),
            "avg_squared_error": float(avg_sq_error),
            "bias2_fraction": float(bias2 / avg_sq_error) if avg_sq_error > 0 else float("nan"),
            "regime": "bias-dominated (data-limited)" if bias2 > variance else "variance-dominated (overfit)"}


def hyperparameter_sweep(X, y, test_frac=0.2):
    X, y = np.asarray(X, float), np.asarray(y, float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_frac, random_state=0)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    grid = {}
    for depth in (3, 5, 8, 12):
        for n_est in (50, 150, 300):
            m = RandomForestRegressor(n_estimators=n_est, max_depth=depth, random_state=0, n_jobs=-1)
            m.fit(Xtr_s, ytr)
            pred = m.predict(Xte_s)
            resid = yte - pred
            tss = np.sum((yte - yte.mean()) ** 2)
            r2 = 1 - np.sum(resid ** 2) / tss if tss > 0 else float("nan")
            grid[f"depth{depth}_nest{n_est}"] = float(r2)
    r2_values = list(grid.values())
    return {"grid": grid, "r2_range": float(max(r2_values) - min(r2_values)),
            "r2_std": float(np.std(r2_values)),
            "stability": "stable across grid" if np.std(r2_values) < 0.1 else "sharp cliff -- fragile"}


def pareto_frontier(X, y, test_frac=0.2):
    X, y = np.asarray(X, float), np.asarray(y, float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_frac, random_state=0)
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    results = {}
    models = bench.classical_models()
    for mname, m in models.items():
        t0 = time.time()
        try:
            m.fit(Xtr_s, ytr)
            pred = np.asarray(m.predict(Xte_s)).reshape(-1)
        except Exception as e:
            continue
        fit_time = time.time() - t0
        resid = yte - pred
        tss = np.sum((yte - yte.mean()) ** 2)
        r2 = 1 - np.sum(resid ** 2) / tss if tss > 0 else float("nan")
        results[mname] = {"fit_time_s": fit_time, "R2": float(r2)}

    for nn_name in bench.NN_NAMES:
        t0 = time.time()
        try:
            pred, _ = bench.nn_predict(nn_name, X.shape[1], Xtr_s, ytr, Xte_s, max(np.std(y), 1e-6))
        except Exception:
            continue
        fit_time = time.time() - t0
        resid = yte - pred
        tss = np.sum((yte - yte.mean()) ** 2)
        r2 = 1 - np.sum(resid ** 2) / tss if tss > 0 else float("nan")
        results[nn_name] = {"fit_time_s": fit_time, "R2": float(r2)}
    return results


def run(name, X, y, out_path):
    results = {
        "bias_variance_decomposition": bias_variance_decomposition(X, y),
        "hyperparameter_sweep": hyperparameter_sweep(X, y),
        "pareto_frontier": pareto_frontier(X, y),
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"{name} -> {out_path}")
    print("  bias-variance:", results["bias_variance_decomposition"]["regime"])
    print("  hyperparam sweep:", results["hyperparameter_sweep"]["stability"])


if __name__ == "__main__":
    lc_cols, lc_X, lc_y, _ = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    cv_cols, cv_X, cv_y, _ = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    run("Loading capacity", lc_X, lc_y, "data/loading_capacity_bv_hp_pareto.json")
    run("Cell viability", cv_X, cv_y, "data/cell_viability_bv_hp_pareto.json")
