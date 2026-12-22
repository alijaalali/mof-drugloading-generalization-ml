"""Learning-curve and parity analysis for every one of the 26 benchmarked
model families, both endpoints, under the source-held-out protocol.
"""
import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import build_loading_capacity_xy, build_cell_viability_xy
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone

from importlib.util import spec_from_file_location, module_from_spec
spec = spec_from_file_location(
    "bench05", os.path.join(os.path.dirname(os.path.abspath(__file__)), "05_full_model_benchmark.py"))
bench05 = module_from_spec(spec)
spec.loader.exec_module(bench05)


def source_held_out_single_split(sources, seed=0, test_frac=0.2):
    unique_sources = np.array(sorted(set(sources)))
    n_s = len(unique_sources)
    n_test_s = max(1, int(round(n_s * test_frac)))
    src_to_idx = {s: [] for s in unique_sources}
    for i, s in enumerate(sources):
        src_to_idx[s].append(i)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_s)
    test_sources = set(unique_sources[perm[:n_test_s]])
    train_sources = set(unique_sources) - test_sources
    test_idx = np.array([i for s in test_sources for i in src_to_idx[s]])
    train_idx = np.array([i for s in train_sources for i in src_to_idx[s]])
    return train_idx, test_idx


def fit_predict(model_name, model_obj, Xtr, ytr, Xte, p, y_scale):
    if model_name in bench05.NN_NAMES:
        pred, _ = bench05.nn_predict(model_name, p, Xtr, ytr, Xte, y_scale)
        return pred
    m = clone(model_obj)
    m.fit(Xtr, ytr)
    return np.asarray(m.predict(Xte)).reshape(-1)


def run_endpoint(name, X, y, sources, fracs=(0.2, 0.4, 0.6, 0.8, 1.0), n_repeat=10):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    sources = list(sources)
    n, p = X.shape
    y_scale = max(np.std(y), 1e-6)
    unique_sources = np.array(sorted(set(sources)))
    n_s = len(unique_sources)
    src_to_idx = {s: [] for s in unique_sources}
    for i, s in enumerate(sources):
        src_to_idx[s].append(i)

    models = bench05.classical_models()
    model_names = list(models.keys()) + list(bench05.NN_NAMES)

    learning_curve = {m: {} for m in model_names}
    for frac in fracs:
        per_model_r2 = {m: [] for m in model_names}
        for rep in range(n_repeat):
            rng = np.random.default_rng(rep)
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
            Xtr_s, Xte_s = scaler.transform(X[train_idx]), scaler.transform(X[test_idx])
            ytr, yte = y[train_idx], y[test_idx]
            for mname in model_names:
                try:
                    mobj = models.get(mname)
                    pred = fit_predict(mname, mobj, Xtr_s, ytr, Xte_s, p, y_scale)
                    resid = yte - pred
                    tss = np.sum((yte - yte.mean()) ** 2)
                    r2 = 1 - np.sum(resid ** 2) / tss if tss > 0 else float("nan")
                    if np.isfinite(r2):
                        per_model_r2[mname].append(r2)
                except Exception:
                    continue
        for mname in model_names:
            vals = per_model_r2[mname]
            learning_curve[mname][frac] = {
                "mean_R2": float(np.nanmean(vals)) if vals else float("nan"),
                "n_repeat_used": len(vals),
            }

    train_idx, test_idx = source_held_out_single_split(sources, seed=0)
    scaler = StandardScaler().fit(X[train_idx])
    Xtr_s, Xte_s = scaler.transform(X[train_idx]), scaler.transform(X[test_idx])
    ytr, yte = y[train_idx], y[test_idx]
    parity = {"y_true": yte.tolist()}
    for mname in model_names:
        try:
            mobj = models.get(mname)
            pred = fit_predict(mname, mobj, Xtr_s, ytr, Xte_s, p, y_scale)
            parity[mname] = pred.tolist()
        except Exception as e:
            print(f"  parity fit failed for {mname}: {e}")

    return learning_curve, parity


if __name__ == "__main__":
    lc_cols, lc_X, lc_y, lc_sources = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    cv_cols, cv_X, cv_y, cv_sources = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    lc_curve, lc_parity = run_endpoint("loading_capacity", lc_X, lc_y, lc_sources)
    with open("data/loading_capacity_all_models_learning_curve.json", "w") as f:
        json.dump(lc_curve, f, indent=2)
    with open("data/loading_capacity_all_models_parity.json", "w") as f:
        json.dump(lc_parity, f, indent=2)

    cv_curve, cv_parity = run_endpoint("cell_viability", cv_X, cv_y, cv_sources)
    with open("data/cell_viability_all_models_learning_curve.json", "w") as f:
        json.dump(cv_curve, f, indent=2)
    with open("data/cell_viability_all_models_parity.json", "w") as f:
        json.dump(cv_parity, f, indent=2)

    print("Done.")
