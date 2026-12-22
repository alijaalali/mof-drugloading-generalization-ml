"""Extract per-row source-publication DOIs from a compiled MOF drug-loading-capacity and cell-viability dataset, and count distinct independent sources behind each table.
"""
import re
from collections import Counter

URL_RE = re.compile(r"https?://doi\.org/\S+", re.IGNORECASE)


def extract_doi_rows(path):
    """Reconstruct one row per line of the raw text dump, re-joining the
    rare case where a long DOI URL wrapped onto its own line."""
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

    out = []
    for row in rows:
        match = URL_RE.search(row)
        if match:
            doi = match.group(0).rstrip(".),;")
            out.append((doi, row))
    return out


def run(raw_text_path, out_csv_path, label):
    rows = extract_doi_rows(raw_text_path)
    dois = [doi for doi, _ in rows]
    counts = Counter(dois)

    with open(out_csv_path, "w") as f:
        f.write("row_index,source_doi,cluster_size,raw_line\n")
        for i, (doi, raw) in enumerate(rows):
            safe_raw = raw.replace('"', "'")
            f.write(f'{i},{doi},{counts[doi]},"{safe_raw}"\n')

    print(f"{label}: {len(rows)} rows, {len(counts)} distinct source DOIs")
    print(f"  largest cluster: {max(counts.values())} rows "
          f"({max(counts.values()) / len(rows):.1%} of this table)")
    print(f"  singleton sources: {sum(1 for v in counts.values() if v == 1)}")
    return rows, counts


if __name__ == "__main__":
    run(
        "data/wang2024_mmc1_raw_text_extract.txt",
        "data/wang2024_loading_capacity_source_provenance.csv",
        "Loading capacity (Table S1)",
    )
    run(
        "data/wang2024_mmc2_raw_text_extract.txt",
        "data/wang2024_cell_viability_source_provenance.csv",
        "Cell viability (Table S2)",
    )
