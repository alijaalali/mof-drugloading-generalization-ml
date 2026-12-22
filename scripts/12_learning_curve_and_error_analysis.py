"""Run a training-set-size learning-curve analysis and a detailed error analysis (parity, residuals, worst-case predictions, cumulative error distribution).
"""
import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import build_loading_capacity_xy, build_cell_viability_xy
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def learning_curve(X, y, sources, fracs=(0.2, 0.4, 0.6, 0.8, 1.0), n_repeat=10, seed0=0):
    X, y = np.asarray(X, float), np.asarray(y, float)
    unique_sources = np.array(sorted(set(sources)))
    n_s = len(unique_sources)
    src_to_idx = {s: [] for s in unique_sources}
    for i, s in enumerate(sources):
        src_to_idx[s].append(i)

    curve = {}
    for frac in fracs:
        r2s = []
        for rep in range(n_repeat):
            rng = np.random.default_rng(seed0 + rep)
            perm = rng.permutation(n_s)
            n_test_s = max(1, int(round(n_s * 0.2)))
            test_sources = set(unique_sources[perm[:n_test_s]])
            remaining_sources = [s for s in unique_sources if s not in test_sources]
            n_train_s = max(1, int(round(len(remaining_sources) * frac)))
            train_sources = set(rng.choice(remaining_sources, size=n_train_s, replace=False))
            test_idx = np.array([i for s in test_sources for i in src_to_idx[s]])
            train_idx = np.array([i for s in train_sources for i in src_to_idx[s]])
            if len(train_idx) < 5 or len(test_idx) == 0:
                continue
            scaler = StandardScaler().fit(X[train_idx])
            model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=rep, n_jobs=-1)
            model.fit(scaler.transform(X[train_idx]), y[train_idx])
            pred = model.predict(scaler.transform(X[test_idx]))
            resid = y[test_idx] - pred
            tss = np.sum((y[test_idx] - y[test_idx].mean()) ** 2)
            r2 = 1 - np.sum(resid ** 2) / tss if tss > 0 else float("nan")
            r2s.append(r2)
        curve[frac] = {"mean_R2": float(np.nanmean(r2s)) if r2s else float("nan"),
                       "std_R2": float(np.nanstd(r2s)) if r2s else float("nan"),
                       "n_repeat_used": len(r2s)}
    return curve


def error_analysis(X, y, sources, names, test_frac=0.2):
    X, y = np.asarray(X, float), np.asarray(y, float)
    rng = np.random.default_rng(0)
    unique_sources = np.array(sorted(set(sources)))
    perm = rng.permutation(len(unique_sources))
    n_test_s = max(1, int(round(len(unique_sources) * test_frac)))
    test_sources = set(unique_sources[perm[:n_test_s]])
    train_idx = [i for i, s in enumerate(sources) if s not in test_sources]
    test_idx = [i for i, s in enumerate(sources) if s in test_sources]

    scaler = StandardScaler().fit(X[train_idx])
    model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=0, n_jobs=-1)
    model.fit(scaler.transform(X[train_idx]), y[train_idx])
    pred = model.predict(scaler.transform(X[test_idx]))
    true = y[test_idx]
    resid = true - pred
    abs_err = np.abs(resid)

    order = np.argsort(-abs_err)
    worst_n = [{"row": names[test_idx[i]] if names else int(test_idx[i]),
                "true": float(true[i]), "pred": float(pred[i]),
                "abs_error": float(abs_err[i]), "source_doi": sources[test_idx[i]]}
               for i in order[:10]]

    sorted_abs_err = np.sort(abs_err)
    cdf_y = np.arange(1, len(sorted_abs_err) + 1) / len(sorted_abs_err)

    return {
        "parity_true": true.tolist(), "parity_pred": pred.tolist(),
        "residuals": resid.tolist(),
        "worst_10": worst_n,
        "cdf_abs_error_sorted": sorted_abs_err.tolist(), "cdf_y": cdf_y.tolist(),
        "pct70_abs_error": float(np.percentile(abs_err, 70)),
        "pct90_abs_error": float(np.percentile(abs_err, 90)),
    }


def run(name, cols, X, y, sources, out_path, name_list=None):
    results = {
        "learning_curve": learning_curve(X, y, sources),
        "error_analysis": error_analysis(X, y, sources, name_list),
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"{name} -> {out_path}")
    print("  learning curve R2 by train fraction:",
          {k: round(v["mean_R2"], 3) for k, v in results["learning_curve"].items()})
    print("  70/90-pct abs error:", results["error_analysis"]["pct70_abs_error"],
          results["error_analysis"]["pct90_abs_error"])


if __name__ == "__main__":
    lc_cols, lc_X, lc_y, lc_sources = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    cv_cols, cv_X, cv_y, cv_sources = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    run("Loading capacity", lc_cols, lc_X, lc_y, lc_sources,
        "data/loading_capacity_learning_curve_error.json")
    run("Cell viability", cv_cols, cv_X, cv_y, cv_sources,
        "data/cell_viability_learning_curve_error.json")
