"""Reconstruct the full row-level, column-labeled MOF drug-loading-capacity and cell-viability datasets from their original published supplementary tables.
"""
import re
import csv

# ---------------------------------------------------------------------
# Table S1 (loading capacity) column schema -- 110 one-hot features
# ---------------------------------------------------------------------
LC_METALS = ["Cr", "Fe", "Zn", "K", "Cd", "V", "Cu", "Zr", "Ni", "Ti",
             "Sm", "Nd", "Co", "Mg", "Dy", "Gd"]
LC_LIGANDS = [
    "1,4-benzenedicarboxylate", "gamma-CD",
    "Benzene-1,3,5-tricarboxylate(1,3,5-BTC)",
    "[1,1';3',1''']terphenyl-4,5',4''-tricarboxylic acid",
    "Isophthalic acid", "3,3',5,5'-Azobenzenetetracarboxylic Acid",
    "1,4-Diazabicyclo[2.2.2]octane",
    "2,6-di(3',5'-dicarboxylphenyl)pyridine",
    "4,4'-bipy[TRUNCATED-VERIFY]",
    "[1,1':3',1''-terphenyl]-3,3'',5,5''-tetracar[TRUNCATED-VERIFY]",
    "tetrakis(4-carboxyphenyl)porphyrin(TCPP)", "2-Methylimidazole",
    "2,2'-bipyridine-5,5'-dicarboxylate(BPYDC)", "2,5-Dioxidoterephthalate",
    "2-aminoterephthalic acid",
    "5,5',5''-(1,3,5-triazine-2,4,6-triyl)tris(azanediyl)triisophthalate",
    "melamine(Me)", "N,N-dimethylacetamide",
    "(1,4-bis(5-carboxy-1H-benzimidazole-2-yl)benzene)",
    "biphenyldicarboxylate(BPDC)", "trans,trans-Muconic Acid",
    "Fumaric acid", "4-Aminobenzene-1,3-dicarboxylic acid",
    "[1,1':4',1''-terphenyl]-4,4''-dicarboxylic acid",
    "pyrazine-2,3-diamine",
]
LC_FUNCGROUPS = ["hydroxyl", "amino", "methyl group"]
LC_FP_BITS = [2, 24, 34, 37, 65, 78, 81, 129, 131, 145, 148, 176, 201, 223,
              234, 250, 251, 269, 284, 315, 342, 351, 353, 357, 362, 379,
              387, 390, 434, 453, 464, 486, 487, 513, 578, 579, 584, 593,
              651, 657, 673, 693, 695, 696, 727, 808, 809, 815, 821, 832,
              842, 843, 850, 864, 876, 894, 898, 905, 927, 936, 947, 956,
              968, 1018, 1019, 1020]

assert len(LC_METALS) == 16
assert len(LC_LIGANDS) == 25
assert len(LC_FUNCGROUPS) == 3
assert len(LC_FP_BITS) == 66
LC_N_FLAGS = len(LC_METALS) + len(LC_LIGANDS) + len(LC_FUNCGROUPS) + len(LC_FP_BITS)
assert LC_N_FLAGS == 110

LC_COLUMN_NAMES = (
    [f"metal_{m}" for m in LC_METALS]
    + [f"ligand_{i + 1}_{l}" for i, l in enumerate(LC_LIGANDS)]
    + [f"funcgroup_{g.replace(' ', '_')}" for g in LC_FUNCGROUPS]
    + [f"fp_bit{b}" for b in LC_FP_BITS]
)

# ---------------------------------------------------------------------
# Table S2 (cell viability) column schema -- 21 one-hot flags + 4 covariates
# ---------------------------------------------------------------------
CV_METALS = ["Cu", "Zr", "Zn", "Cr", "Fe"]
CV_LIGANDS = [
    "Imidazole-2-carboxaldehyde", "4,4-dithiobisbenzoic acid",
    "Terephthalic acid", "benzene-1,3,5-tricarboxylic acid",
    "4',4'',4''',4''''-(ethene-1,1,2,2-tetrayl)tetrabiphenyl-4-carboxylic acid",
    "(2E,2'E)-3,3'-(naphthalene-1,4-diyl)diacrylic acid",
    "(2E,2'E)-3,3'-(quinoline-5,8-diyl)diacrylic acid",
    "1,4-bis(triazol-1-yl)terephthalic acid", "2-Methylimidazole",
    "tetrakis(4-carboxyphenyl)porphyrin",
]
CV_FUNCGROUPS = ["sulfhydryl group", "amino"]
CV_CELLLINES = ["normal cells", "cancer cells", "human cells", "mouse cells"]

assert len(CV_METALS) == 5
assert len(CV_LIGANDS) == 10
assert len(CV_FUNCGROUPS) == 2
assert len(CV_CELLLINES) == 4
CV_N_FLAGS = len(CV_METALS) + len(CV_LIGANDS) + len(CV_FUNCGROUPS) + len(CV_CELLLINES)
assert CV_N_FLAGS == 21

CV_COLUMN_NAMES = (
    [f"metal_{m}" for m in CV_METALS]
    + [f"ligand_{i + 1}_{l}" for i, l in enumerate(CV_LIGANDS)]
    + [f"funcgroup_{g.replace(' ', '_')}" for g in CV_FUNCGROUPS]
    + [f"cellline_{c.replace(' ', '_')}" for c in CV_CELLLINES]
)

URL_RE = re.compile(r"https?://doi\.org/\S+", re.IGNORECASE)


def extract_doi_rows(path):
    """Reconstruct one intact line per actual data row from a raw
    `pdftotext -raw` dump, re-joining the rare row whose DOI URL wrapped
    onto its own line. Shared logic with
    `02_wang2024_source_audit.py` -- kept duplicated here (not
    imported) so this script stays a single, self-contained, re-runnable
    file."""
    with open(path) as f:
        lines = [line.rstrip("\n") for line in f]
    rows, pending = [], None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        has_url = bool(URL_RE.search(line))
        is_url_only = bool(re.fullmatch(r"https?://\S+", line))
        if pending is not None:
            merged = pending + " " + line
            if URL_RE.search(merged):
                rows.append(merged)
                pending = None
                continue
            rows.append(pending)
            pending = None
        if has_url or is_url_only:
            rows.append(line)
        else:
            tokens = line.split()
            digit_like = sum(1 for t in tokens if re.fullmatch(r"-?\d+(\.\d+)?", t))
            if len(tokens) >= 15 and digit_like >= 10:
                pending = line
    if pending is not None:
        rows.append(pending)
    return rows


def build_loading_capacity_table(raw_text_path, out_csv_path):
    raw_rows = extract_doi_rows(raw_text_path)
    parsed, n_bad = [], 0
    for r in raw_rows:
        m = URL_RE.search(r)
        if m is None:
            n_bad += 1
            continue
        doi = m.group(0).rstrip(".),;")
        tokens = r[:m.start()].strip().split()
        if not tokens:
            n_bad += 1
            continue
        value, rest = tokens[-1], tokens[:-1]
        if len(rest) < LC_N_FLAGS:
            n_bad += 1
            continue
        feature_tokens = rest[-LC_N_FLAGS:]
        name_tokens = rest[:-LC_N_FLAGS]
        if not all(t in ("0", "1") for t in feature_tokens):
            n_bad += 1
            continue
        try:
            float(value)
        except ValueError:
            n_bad += 1
            continue
        parsed.append((" ".join(name_tokens), feature_tokens, value, doi))

    with open(out_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "mof_name_fragment"] + LC_COLUMN_NAMES
                    + ["loading_capacity_g_per_g", "source_doi"])
        for i, (name, feats, value, doi) in enumerate(parsed):
            w.writerow([i, name] + feats + [value, doi])

    print(f"Loading capacity: {len(parsed)} rows reconstructed "
          f"({n_bad} rejected) -> {out_csv_path}")
    return parsed


def build_cell_viability_table(raw_text_path, out_csv_path):
    raw_rows = extract_doi_rows(raw_text_path)
    n_trailing_numeric = 5  # zeta, size, time, concentration, viability(target)
    n_before_doi = CV_N_FLAGS + n_trailing_numeric
    parsed, n_bad = [], 0
    for r in raw_rows:
        m = URL_RE.search(r)
        if m is None:
            n_bad += 1
            continue
        doi = m.group(0).rstrip(".),;")
        tokens = r[:m.start()].strip().split()
        if len(tokens) < n_before_doi:
            n_bad += 1
            continue
        numeric_block = tokens[-n_before_doi:]
        name_tokens = tokens[:-n_before_doi]
        flags = numeric_block[:CV_N_FLAGS]
        zeta, size, time_h, conc, viability = numeric_block[CV_N_FLAGS:]
        if not all(t in ("0", "1") for t in flags):
            n_bad += 1
            continue
        try:
            [float(x) for x in (zeta, size, time_h, conc, viability)]
        except ValueError:
            n_bad += 1
            continue
        parsed.append((" ".join(name_tokens), flags, zeta, size, time_h, conc, viability, doi))

    with open(out_csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "mof_name_fragment"] + CV_COLUMN_NAMES
                    + ["zeta_potential_mV", "size_nm", "time_h",
                       "concentration_ug_ml", "cell_viability_pct", "source_doi"])
        for i, row in enumerate(parsed):
            name, flags, zeta, size, time_h, conc, viability, doi = row
            w.writerow([i, name] + flags + [zeta, size, time_h, conc, viability, doi])

    print(f"Cell viability: {len(parsed)} rows reconstructed "
          f"({n_bad} rejected) -> {out_csv_path}")
    return parsed


if __name__ == "__main__":
    build_loading_capacity_table(
        "data/wang2024_mmc1_raw_text_extract.txt",
        "data/wang2024_loading_capacity_FULL_reconstructed.csv",
    )
    build_cell_viability_table(
        "data/wang2024_mmc2_raw_text_extract.txt",
        "data/wang2024_cell_viability_FULL_reconstructed.csv",
    )
