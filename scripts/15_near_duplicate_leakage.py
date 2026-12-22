"""Quantify near-duplicate and exact-duplicate feature-vector leakage between training and test splits, and measure the resulting accuracy gap.
"""
import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import build_loading_capacity_xy, build_cell_viability_xy
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler


def r2(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    tss = np.sum((y_true - y_true.mean()) ** 2)
    if tss <= 0 or len(y_true) < 2:
        return float("nan")
    return float(1 - np.sum((y_true - y_pred) ** 2) / tss)


def exact_duplicate_rate(X, identity_cols=None, decimals=4):
    """Fraction of ALL rows in X that have >=1 exact duplicate among the
    OTHER rows (full feature vector, rounded to `decimals`)."""
    X = np.asarray(X, float)
    keys = [tuple(np.round(row, decimals)) for row in X]
    from collections import Counter
    counts = Counter(keys)
    n_dup_rows = sum(1 for k in keys if counts[k] > 1)
    n_dup_groups = sum(1 for c in counts.values() if c > 1)
    return {
        "n_rows": len(X), "n_rows_with_an_exact_duplicate": n_dup_rows,
        "fraction_rows_with_an_exact_duplicate": n_dup_rows / len(X),
        "n_exact_duplicate_groups": n_dup_groups,
        "largest_exact_duplicate_group_size": max(counts.values()),
    }


def identity_near_duplicate_rate(X, cols, identity_prefixes, decimals=4):
    """Fraction of rows that share the exact same IDENTITY flags (metal/
    ligand/func-group/cell-line one-hot columns) with >=1 other row, but
    differ in at least one continuous covariate -- i.e. a different
    dose/time point of the same underlying MOF-cell-line system."""
    X = np.asarray(X, float)
    identity_idx = [i for i, c in enumerate(cols)
                     if any(c.startswith(p) for p in identity_prefixes)]
    full_keys = [tuple(np.round(row, decimals)) for row in X]
    identity_keys = [tuple(np.round(row[identity_idx], decimals)) for row in X]
    from collections import defaultdict
    by_identity = defaultdict(list)
    for i, k in enumerate(identity_keys):
        by_identity[k].append(i)

    n_near_dup_rows = 0
    for k, idxs in by_identity.items():
        if len(idxs) < 2:
            continue
        full_subkeys = set(full_keys[i] for i in idxs)
        if len(full_subkeys) > 1 or len(idxs) > len(full_subkeys):
            # same identity, but not all rows are exact duplicates of each
            # other -> at least one pair differs only in a covariate
            n_near_dup_rows += len(idxs)
    return {
        "n_rows": len(X), "n_rows_sharing_identity_with_another_row": n_near_dup_rows,
        "fraction_rows_sharing_identity_with_another_row": n_near_dup_rows / len(X),
        "n_identity_groups_with_multiple_rows": sum(1 for idxs in by_identity.values() if len(idxs) > 1),
    }


def leaked_vs_clean_r2(X, y, n_repeats=25, test_frac=0.2, decimals=4, seed0=0):
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    leaked_r2s, clean_r2s, leaked_fracs = [], [], []

    for rep in range(n_repeats):
        rng = np.random.default_rng(seed0 + rep)
        idx = rng.permutation(n)
        n_test = max(1, int(round(n * test_frac)))
        test_idx, train_idx = idx[:n_test], idx[n_test:]

        train_keys = set(tuple(np.round(X[i], decimals)) for i in train_idx)
        is_leaked = np.array([tuple(np.round(X[i], decimals)) in train_keys for i in test_idx])

        scaler = StandardScaler().fit(X[train_idx])
        model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=rep, n_jobs=-1)
        model.fit(scaler.transform(X[train_idx]), y[train_idx])
        pred = model.predict(scaler.transform(X[test_idx]))

        leaked_fracs.append(is_leaked.mean())
        if is_leaked.sum() >= 2:
            leaked_r2s.append(r2(y[test_idx][is_leaked], pred[is_leaked]))
        if (~is_leaked).sum() >= 2:
            clean_r2s.append(r2(y[test_idx][~is_leaked], pred[~is_leaked]))

    return {
        "mean_fraction_test_rows_leaked_per_split": float(np.mean(leaked_fracs)),
        "R2_on_leaked_test_rows_mean": float(np.nanmean(leaked_r2s)) if leaked_r2s else float("nan"),
        "R2_on_clean_test_rows_mean": float(np.nanmean(clean_r2s)) if clean_r2s else float("nan"),
        "n_splits_with_enough_leaked_rows": len(leaked_r2s),
        "n_splits_with_enough_clean_rows": len(clean_r2s),
    }


def run(name, cols, X, y, identity_prefixes, out_path):
    results = {
        "exact_duplicate_rate_whole_table": exact_duplicate_rate(X),
        "leaked_vs_clean_R2_under_random_split": leaked_vs_clean_r2(X, y),
    }
    if identity_prefixes:
        results["identity_near_duplicate_rate_whole_table"] = identity_near_duplicate_rate(
            X, cols, identity_prefixes)

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"{name} -> {out_path}")
    print("  exact-duplicate rate:",
          results["exact_duplicate_rate_whole_table"]["fraction_rows_with_an_exact_duplicate"])
    print("  leaked vs clean R2:", results["leaked_vs_clean_R2_under_random_split"])
    if identity_prefixes:
        print("  identity-near-duplicate rate:",
              results["identity_near_duplicate_rate_whole_table"]["fraction_rows_sharing_identity_with_another_row"])


if __name__ == "__main__":
    lc_cols, lc_X, lc_y, _ = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    cv_cols, cv_X, cv_y, _ = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    run("Loading capacity", lc_cols, lc_X, lc_y, identity_prefixes=None,
        out_path="data/loading_capacity_near_duplicate_leakage.json")
    run("Cell viability", cv_cols, cv_X, cv_y,
        identity_prefixes=["metal_", "ligand_", "funcgroup_", "cellline_"],
        out_path="data/cell_viability_near_duplicate_leakage.json")
