"""Shared loader for the two reconstructed MOF drug-loading-capacity and cell-viability tables.
"""
import csv


def load_csv(path):
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        rows = [dict(zip(header, row)) for row in r]
    return header, rows


def build_loading_capacity_xy(path):
    header, rows = load_csv(path)
    feature_cols = [c for c in header
                    if c not in ("row_index", "mof_name_fragment",
                                 "loading_capacity_g_per_g", "source_doi")]
    X, y, sources = [], [], []
    for row in rows:
        X.append([float(row[c]) for c in feature_cols])
        y.append(float(row["loading_capacity_g_per_g"]))
        sources.append(row["source_doi"])
    return feature_cols, X, y, sources


def build_cell_viability_xy(path):
    header, rows = load_csv(path)
    feature_cols = [c for c in header
                    if c not in ("row_index", "mof_name_fragment",
                                 "cell_viability_pct", "source_doi")]
    X, y, sources = [], [], []
    for row in rows:
        X.append([float(row[c]) for c in feature_cols])
        y.append(float(row["cell_viability_pct"]))
        sources.append(row["source_doi"])
    return feature_cols, X, y, sources
