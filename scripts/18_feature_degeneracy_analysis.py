"""Identify feature-encoding collisions where chemically distinct records share an identical feature vector, and quantify the resulting irreducible error floor.
"""
import sys
import os
import json
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import load_csv


def analyze(path, target_col, decimals=4):
    header, rows = load_csv(path)
    feat_cols = [c for c in header
                 if c not in ("row_index", "mof_name_fragment", target_col, "source_doi")]

    groups = defaultdict(list)
    for r in rows:
        key = tuple(round(float(r[c]), decimals) for c in feat_cols)
        groups[key].append(r)

    true_collisions, genuine_repeats = [], []
    for key, members in groups.items():
        if len(members) < 2:
            continue
        identities = set((m["mof_name_fragment"].strip(), m["source_doi"].strip()) for m in members)
        if len(identities) > 1:
            true_collisions.append(members)
        else:
            genuine_repeats.append(members)

    all_y = np.array([float(r[target_col]) for r in rows])
    total_var = np.var(all_y)

    collision_rows = sum(len(m) for m in true_collisions)
    collision_spreads = []
    collision_detail = []
    for members in true_collisions:
        ys = np.array([float(m[target_col]) for m in members])
        collision_spreads.append({"range": float(ys.max() - ys.min()), "std": float(ys.std())})
        collision_detail.append({
            "members": [{"mof": m["mof_name_fragment"], "doi": m["source_doi"],
                         "target": float(m[target_col])} for m in members],
        })

    repeat_rows = sum(len(m) for m in genuine_repeats)

    mean_within_group_var = float(np.mean([s["std"] ** 2 for s in collision_spreads])) if collision_spreads else 0.0
    # irreducible MSE contribution: for each collision group, the best any
    # model can do is predict the group mean, leaving residual variance =
    # that group's own within-group variance, averaged (weighted by group
    # size) across all collision rows.
    weighted_irreducible_mse = 0.0
    if true_collisions:
        total_w = 0
        for members in true_collisions:
            ys = np.array([float(m[target_col]) for m in members])
            w = len(members)
            weighted_irreducible_mse += w * np.var(ys)
            total_w += w
        weighted_irreducible_mse /= total_w

    return {
        "n_rows_total": len(rows),
        "n_duplicate_feature_vector_groups": len(true_collisions) + len(genuine_repeats),
        "n_true_collision_groups": len(true_collisions),
        "n_rows_in_true_collision_groups": collision_rows,
        "fraction_rows_in_true_collision_groups": collision_rows / len(rows),
        "n_genuine_repeat_groups": len(genuine_repeats),
        "n_rows_in_genuine_repeat_groups": repeat_rows,
        "irreducible_mse_floor_for_collision_rows": weighted_irreducible_mse,
        "irreducible_mse_as_fraction_of_total_target_variance": (
            weighted_irreducible_mse / total_var if total_var > 0 else float("nan")),
        "total_target_variance": float(total_var),
        "example_collision_groups": collision_detail[:5],
    }


if __name__ == "__main__":
    lc = analyze("data/wang2024_loading_capacity_FULL_reconstructed.csv", "loading_capacity_g_per_g")
    with open("data/loading_capacity_feature_degeneracy.json", "w") as f:
        json.dump(lc, f, indent=2)
    print("Loading capacity -> data/loading_capacity_feature_degeneracy.json")
    print(f"  {lc['n_true_collision_groups']} true-collision groups, "
          f"{lc['n_rows_in_true_collision_groups']} rows "
          f"({lc['fraction_rows_in_true_collision_groups']:.1%} of all rows)")
    print(f"  irreducible MSE floor: {lc['irreducible_mse_floor_for_collision_rows']:.4f} "
          f"({lc['irreducible_mse_as_fraction_of_total_target_variance']:.1%} of total target variance)")

    cv = analyze("data/wang2024_cell_viability_FULL_reconstructed.csv", "cell_viability_pct")
    with open("data/cell_viability_feature_degeneracy.json", "w") as f:
        json.dump(cv, f, indent=2)
    print("\nCell viability -> data/cell_viability_feature_degeneracy.json")
    print(f"  {cv['n_true_collision_groups']} true-collision groups, "
          f"{cv['n_rows_in_true_collision_groups']} rows "
          f"({cv['fraction_rows_in_true_collision_groups']:.1%} of all rows)")
    print(f"  irreducible MSE floor: {cv['irreducible_mse_floor_for_collision_rows']:.4f} "
          f"({cv['irreducible_mse_as_fraction_of_total_target_variance']:.1%} of total target variance)")
    print(f"  (note: for viability, the identity+dose schema is expected to "
          f"produce many GENUINE repeats -- same MOF/cell-line at different "
          f"concentration/time, already accounted for in script 15 -- "
          f"the number that matters here is specifically n_true_collision_groups)")
