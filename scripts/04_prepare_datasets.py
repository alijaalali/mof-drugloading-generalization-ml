"""Load the reconstructed MOF drug-loading-capacity and cell-viability datasets into model-ready feature matrices, and check an independent ibuprofen-only dataset for row-level duplication against the main dataset.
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


def liu2022_duplicate_check(liu_path, wang_loading_path):
    _, liu_rows = load_csv(liu_path)
    _, wang_rows = load_csv(wang_loading_path)

    def norm_doi(s):
        s = s.strip().rstrip(".),;")
        s = s.lower().replace("https://doi.org/", "").replace("http://doi.org/", "")
        return s

    wang_pairs = {}
    for row in wang_rows:
        key = (norm_doi(row["source_doi"]),
               round(float(row["loading_capacity_g_per_g"]), 4))
        wang_pairs.setdefault(key, []).append(row["row_index"])

    n_matched = 0
    matches = []
    import re
    for row in liu_rows:
        ref = row.get("reference", "")
        loading = None
        for k, v in row.items():
            if "loading capacity" in k.lower():
                loading = v
                break
        if loading is None:
            continue
        m = re.search(r"10\.\S+", ref)
        if not m:
            continue
        doi = norm_doi(m.group(0))
        try:
            val = round(float(loading), 4)
        except ValueError:
            continue
        key = (doi, val)
        if key in wang_pairs:
            n_matched += 1
            matches.append((key, wang_pairs[key]))

    return n_matched, len(liu_rows), matches


if __name__ == "__main__":
    lc_cols, lc_X, lc_y, lc_sources = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    cv_cols, cv_X, cv_y, cv_sources = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    print(f"Loading capacity: {len(lc_X)} rows x {len(lc_cols)} features, "
          f"{len(set(lc_sources))} distinct sources")
    print(f"Cell viability:   {len(cv_X)} rows x {len(cv_cols)} features, "
          f"{len(set(cv_sources))} distinct sources")

    n_matched, n_liu, matches = liu2022_duplicate_check(
        "data/liu2022_ibuprofen_mof_n40.csv",
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    print(f"\nLiu et al. (2022) duplicate check: {n_matched}/{n_liu} rows "
          f"match a Wang et al. (2024) loading-capacity row on "
          f"(source DOI, loading-capacity value).")
    if n_matched > 0:
        print("Example matches (Liu-2022 key -> Wang row_index):")
        for key, idxs in matches[:5]:
            print(f"  {key} -> Wang rows {idxs}")
