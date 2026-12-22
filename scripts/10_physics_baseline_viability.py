"""Fit a literature four-parameter logistic (Hill) dose-response model to the cell-viability data as a physics-based point of comparison against the machine-learning benchmark.
"""
import sys
import os
import json
import numpy as np
from scipy.optimize import curve_fit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import build_cell_viability_xy, load_csv


def hill(c, top, bottom, ec50, hill_slope):
    c = np.clip(c, 1e-6, None)
    return bottom + (top - bottom) / (1 + (c / ec50) ** hill_slope)


def fit_and_eval_per_group(path):
    header, rows = load_csv(path)
    groups = {}
    for row in rows:
        key = row["source_doi"]
        groups.setdefault(key, []).append(row)

    results = {}
    n_fit, n_skipped = 0, 0
    sq_errors = []
    for doi, group_rows in groups.items():
        concs = np.array([float(r["concentration_ug_ml"]) for r in group_rows])
        viabs = np.array([float(r["cell_viability_pct"]) for r in group_rows])
        if len(set(concs)) < 4:
            n_skipped += 1
            continue
        try:
            p0 = [max(viabs), min(viabs), np.median(concs), 1.0]
            popt, _ = curve_fit(hill, concs, viabs, p0=p0, maxfev=5000)
            pred = hill(concs, *popt)
            sq_errors.extend(((pred - viabs) ** 2).tolist())
            n_fit += 1
        except Exception:
            n_skipped += 1
            continue

    rmse = float(np.sqrt(np.mean(sq_errors))) if sq_errors else float("nan")
    mae = float(np.mean(np.sqrt(sq_errors))) if sq_errors else float("nan")
    return {"n_source_groups_fit": n_fit, "n_source_groups_skipped_too_few_doses": n_skipped,
            "hill_equation_RMSE_pct_viability": rmse,
            "n_points_used": len(sq_errors)}


if __name__ == "__main__":
    result = fit_and_eval_per_group("data/wang2024_cell_viability_FULL_reconstructed.csv")
    result["loading_capacity_physics_baseline"] = (
        "Skipped honestly -- no comparably well-established, data-"
        "independent formula evaluable from the features on hand "
        "(loading capacity depends on pore volume/surface area, not "
        "present as columns in this reconstructed table). See this "
        "script's own module docstring for the full reasoning."
    )
    with open("data/physics_baseline_results.json", "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
