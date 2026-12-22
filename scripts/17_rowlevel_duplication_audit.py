"""Audit row-level duplication within each dataset, independent of source-publication clustering.
"""
import sys
import os
import json
from collections import defaultdict
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import build_loading_capacity_xy, build_cell_viability_xy


def duplication_audit(X, decimals=4):
    X = np.asarray(X, float)
    keys = [tuple(np.round(row, decimals)) for row in X]
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)

    n_unique_feature_vectors = len(groups)
    n_rows = len(X)
    group_sizes = sorted((len(v) for v in groups.values()), reverse=True)
    n_rows_in_a_duplicate_group = sum(s for s in group_sizes if s > 1)

    return {
        "n_rows": n_rows,
        "n_unique_feature_vectors": n_unique_feature_vectors,
        "effective_n_as_fraction_of_nominal_n": n_unique_feature_vectors / n_rows,
        "n_rows_belonging_to_a_duplicate_group_size_ge2": n_rows_in_a_duplicate_group,
        "fraction_rows_in_a_duplicate_group": n_rows_in_a_duplicate_group / n_rows,
        "n_duplicate_groups_size_ge2": sum(1 for s in group_sizes if s > 1),
        "largest_duplicate_group_size": group_sizes[0] if group_sizes else 1,
        "group_size_histogram": {str(s): group_sizes.count(s) for s in sorted(set(group_sizes))},
    }


def run(name, X, out_path):
    results = duplication_audit(X)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"{name} -> {out_path}")
    print(f"  {results['n_rows']} nominal rows -> "
          f"{results['n_unique_feature_vectors']} unique feature vectors "
          f"({results['effective_n_as_fraction_of_nominal_n']:.1%} of nominal n)")
    print(f"  largest duplicate group: {results['largest_duplicate_group_size']} rows")


if __name__ == "__main__":
    _, lc_X, _, _ = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    _, cv_X, _, _ = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    run("Loading capacity", lc_X, "data/loading_capacity_rowlevel_duplication.json")
    run("Cell viability", cv_X, "data/cell_viability_rowlevel_duplication.json")
