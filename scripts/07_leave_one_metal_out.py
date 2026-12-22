"""Test zero-shot extrapolation by holding out every row containing a given metal and measuring accuracy on the held-out metal.
"""
import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import build_loading_capacity_xy, build_cell_viability_xy
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.preprocessing import StandardScaler


def metric_battery(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    resid = y_true - y_pred
    tss = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - np.sum(resid ** 2) / tss if tss > 0 else float("nan")
    return {"n": len(y_true), "MAE": float(np.mean(np.abs(resid))),
            "RMSE": float(np.sqrt(np.mean(resid ** 2))), "R2": float(r2)}


def run(name, cols, X, y, metal_prefix, out_path):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    metal_cols = [i for i, c in enumerate(cols) if c.startswith(metal_prefix)]
    metal_names = [cols[i].replace(metal_prefix, "") for i in metal_cols]

    results = {}
    for mi, metal_name in zip(metal_cols, metal_names):
        test_mask = X[:, mi] == 1
        train_mask = ~test_mask
        if test_mask.sum() < 3 or train_mask.sum() < 10:
            results[metal_name] = {"skipped": "too few rows", "n_test": int(test_mask.sum())}
            continue
        Xtr, Xte = X[train_mask], X[test_mask]
        ytr, yte = y[train_mask], y[test_mask]
        scaler = StandardScaler().fit(Xtr)
        Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

        rf = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=0, n_jobs=-1).fit(Xtr_s, ytr)
        xgbm = xgb.XGBRegressor(n_estimators=300, max_depth=4, verbosity=0, random_state=0).fit(Xtr_s, ytr)

        results[metal_name] = {
            "n_test": int(test_mask.sum()), "n_train": int(train_mask.sum()),
            "RandomForest": metric_battery(yte, rf.predict(Xte_s)),
            "XGBoost": metric_battery(yte, xgbm.predict(Xte_s)),
        }

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"{name} leave-one-metal-out -> {out_path}")
    for metal, r in results.items():
        if "skipped" in r:
            print(f"  {metal}: skipped ({r['n_test']} rows)")
        else:
            print(f"  {metal}: n_test={r['n_test']}, RF R2={r['RandomForest']['R2']:.3f}, "
                  f"XGB R2={r['XGBoost']['R2']:.3f}")


if __name__ == "__main__":
    lc_cols, lc_X, lc_y, _ = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    cv_cols, cv_X, cv_y, _ = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    run("Loading capacity", lc_cols, lc_X, lc_y, "metal_",
        "data/loading_capacity_leave_one_metal_out.json")
    run("Cell viability", cv_cols, cv_X, cv_y, "metal_",
        "data/cell_viability_leave_one_metal_out.json")
