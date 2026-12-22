"""Run local-gradient sensitivity analysis, global Sobol sensitivity analysis, and a one-at-a-time input-perturbation sweep.
"""
import sys
import os
import json
import numpy as np
from scipy.stats import qmc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import build_loading_capacity_xy, build_cell_viability_xy
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


def fit_representative_model(X, y, test_frac=0.2, seed=0):
    X, y = np.asarray(X, float), np.asarray(y, float)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_frac, random_state=seed)
    scaler = StandardScaler().fit(Xtr)
    model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=seed, n_jobs=-1)
    model.fit(scaler.transform(Xtr), ytr)
    return model, scaler, Xtr


def local_gradient_sensitivity(model, scaler, X, cols, n_points=40, h=1e-3, seed=0):
    """Central finite-difference gradient of the model's prediction
    w.r.t. each SCALED feature, evaluated at n_points real data rows and
    averaged in absolute value -- a local sensitivity measure, as
    distinct from the global Sobol indices below."""
    rng = np.random.default_rng(seed)
    X = np.asarray(X, float)
    idx = rng.choice(len(X), size=min(n_points, len(X)), replace=False)
    Xs = scaler.transform(X[idx])
    n, p = Xs.shape
    grad_abs_sum = np.zeros(p)
    for j in range(p):
        plus, minus = Xs.copy(), Xs.copy()
        plus[:, j] += h
        minus[:, j] -= h
        d = (model.predict(plus) - model.predict(minus)) / (2 * h)
        grad_abs_sum[j] = np.mean(np.abs(d))
    order = np.argsort(-grad_abs_sum)
    return {cols[i]: float(grad_abs_sum[i]) for i in order[:15]}


def one_at_a_time_perturbation(model, scaler, X, cols, frac=0.1, seed=0):
    """Simple input-perturbation sweep: for each feature, shift it by
    +/- `frac` of its own observed range (continuous features) or flip
    it 0<->1 (binary one-hot features), at the dataset mean point, and
    report the resulting |delta prediction|."""
    X = np.asarray(X, float)
    base_raw = X.mean(axis=0, keepdims=True)
    base_pred = model.predict(scaler.transform(base_raw))[0]
    deltas = {}
    for j, name in enumerate(cols):
        unique_vals = np.unique(X[:, j])
        is_binary = set(unique_vals) <= {0.0, 1.0}
        pert = base_raw.copy()
        if is_binary:
            pert[0, j] = 1.0 - base_raw[0, j]
        else:
            rng_j = X[:, j].max() - X[:, j].min()
            pert[0, j] = base_raw[0, j] + frac * rng_j
        pred = model.predict(scaler.transform(pert))[0]
        deltas[name] = float(abs(pred - base_pred))
    order = sorted(deltas, key=deltas.get, reverse=True)[:15]
    return {k: deltas[k] for k in order}


def sobol_indices(model, scaler, X, cols, n_base=256, seed=0):
    """First-order (S1) and total-order (ST) Sobol indices via Saltelli's
    estimator, surrogate = the already-fitted model, sampled over each
    feature's own observed [min, max] range using a Sobol low-discrepancy
    sequence for A and B.
    """
    X = np.asarray(X, float)
    n, d = X.shape
    lo, hi = X.min(axis=0), X.max(axis=0)
    rng_width = np.where(hi > lo, hi - lo, 1.0)

    sampler = qmc.Sobol(d=2 * d, scramble=True, seed=seed)
    m = int(np.ceil(np.log2(n_base)))
    u = sampler.random_base2(m=m)  # shape (2**m, 2*d), in [0,1)
    A = lo + u[:, :d] * rng_width
    B = lo + u[:, d:] * rng_width
    N = A.shape[0]

    def f(mat):
        return model.predict(scaler.transform(mat))

    fA = f(A)
    fB = f(B)
    f0 = fA.mean()
    var_total = np.var(np.concatenate([fA, fB]))
    if var_total <= 0:
        var_total = 1e-12

    S1 = np.zeros(d)
    ST = np.zeros(d)
    for j in range(d):
        AB_j = A.copy()
        AB_j[:, j] = B[:, j]
        fAB_j = f(AB_j)
        # Saltelli (2002) first-order and total-order estimators
        S1[j] = np.mean(fB * (fAB_j - fA)) / var_total
        ST[j] = 0.5 * np.mean((fA - fAB_j) ** 2) / var_total

    order = np.argsort(-ST)
    top = order[:15]
    return {
        "n_model_evaluations": int(N * (d + 2)),
        "S1_top15": {cols[i]: float(S1[i]) for i in top},
        "ST_top15": {cols[i]: float(ST[i]) for i in top},
        "sum_S1_all_features": float(S1.sum()),
        "note": ("sum(S1) substantially below 1 indicates strong higher-order "
                 "feature interactions, not additive single-feature effects; "
                 "ST >> S1 for the same feature indicates that feature matters "
                 "mainly through interactions, not on its own."),
    }


def run(name, cols, X, y, out_path):
    model, scaler, Xtr = fit_representative_model(X, y)
    results = {
        "local_gradient_sensitivity_top15": local_gradient_sensitivity(model, scaler, X, cols),
        "one_at_a_time_perturbation_top15": one_at_a_time_perturbation(model, scaler, X, cols),
        "sobol_indices": sobol_indices(model, scaler, X, cols),
    }
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"{name} -> {out_path}")
    print("  local-gradient top-5:",
          dict(list(results["local_gradient_sensitivity_top15"].items())[:5]))
    print("  Sobol ST top-5:",
          dict(list(results["sobol_indices"]["ST_top15"].items())[:5]))
    print("  sum(S1):", results["sobol_indices"]["sum_S1_all_features"])


if __name__ == "__main__":
    lc_cols, lc_X, lc_y, _ = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    cv_cols, cv_X, cv_y, _ = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    run("Loading capacity", lc_cols, lc_X, lc_y, "data/loading_capacity_sensitivity.json")
    run("Cell viability", cv_cols, cv_X, cv_y, "data/cell_viability_sensitivity.json")
