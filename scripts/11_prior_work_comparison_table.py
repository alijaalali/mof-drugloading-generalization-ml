"""Assemble a comparison table of every previously published accuracy claim on this dataset alongside this project's own benchmark results.
"""
import json

PRIOR_WORK = [
    {"study": "Wang et al. 2024 (Int. J. Pharm.)",
     "dataset": "161 (loading) / 444 (viability) rows, single random split",
     "endpoint": "loading capacity", "headline_R2": 0.907, "protocol": "random split"},
    {"study": "Wang et al. 2024 (Int. J. Pharm.)",
     "dataset": "161 (loading) / 444 (viability) rows, single random split",
     "endpoint": "cell viability", "headline_R2": 0.856, "protocol": "random split"},
    {"study": "Huwaimel & Alqarni 2025 (Sci. Rep.)",
     "dataset": "same 161/444-row table", "endpoint": "loading capacity",
     "headline_R2": 0.99917, "protocol": "random split (test R2)"},
    {"study": "Huwaimel & Alqarni 2025 (Sci. Rep.)",
     "dataset": "same 161/444-row table", "endpoint": "cell viability",
     "headline_R2": 0.99111, "protocol": "random split (test R2)"},
    {"study": "Qin et al. 2026 (Front. Chem.)",
     "dataset": "same 161/444-row table", "endpoint": "loading capacity",
     "headline_R2": 0.99878, "protocol": "cross-validation"},
    {"study": "Qin et al. 2026 (Front. Chem.)",
     "dataset": "same 161/444-row table", "endpoint": "cell viability",
     "headline_R2": 0.99911, "protocol": "cross-validation"},
    {"study": "Alshehri & Pishnamazi 2026 (Front. Chem.)",
     "dataset": "same 161/444-row table", "endpoint": "loading capacity",
     "headline_R2": 0.9924, "protocol": "test split"},
    {"study": "Alshehri & Pishnamazi 2026 (Front. Chem.)",
     "dataset": "same 161/444-row table", "endpoint": "cell viability",
     "headline_R2": 0.9987, "protocol": "test split"},
    {"study": "Abu-Hamdeh et al. 2026 (Front. Med.)",
     "dataset": "same 161/444-row table, duplicate-safe 20% holdout",
     "endpoint": "loading capacity", "headline_R2": 0.557, "protocol": "duplicate-safe holdout"},
    {"study": "Abu-Hamdeh et al. 2026 (Front. Med.)",
     "dataset": "same 161/444-row table, duplicate-safe 20% holdout",
     "endpoint": "cell viability", "headline_R2": 0.774, "protocol": "duplicate-safe holdout"},
    {"study": "Abu-Hamdeh et al. 2026 (Front. Med.)",
     "dataset": "same 161/444-row table, SOURCE-held-out 20%",
     "endpoint": "loading capacity", "headline_R2": "negative (not stated precisely)",
     "protocol": "source-publication-held-out"},
    {"study": "Abu-Hamdeh et al. 2026 (Front. Med.)",
     "dataset": "same 161/444-row table, SOURCE-held-out 20%",
     "endpoint": "cell viability", "headline_R2": "negative (not stated precisely)",
     "protocol": "source-publication-held-out"},
]


def load_this_paper_headline(json_path, protocol):
    with open(json_path) as f:
        res = json.load(f)
    # headline = best model's R2 mean under the given protocol
    best = max(
        ((m, d[protocol]["R2_mean"]) for m, d in res.items() if protocol in d and "R2_mean" in d[protocol]),
        key=lambda t: t[1], default=(None, float("nan")))
    return best


if __name__ == "__main__":
    table = list(PRIOR_WORK)
    try:
        for endpoint, path in [
            ("loading capacity", "data/benchmark_results_loading_capacity.json"),
            ("cell viability", "data/benchmark_results_cell_viability.json"),
        ]:
            for proto, label in [("random", "random split"),
                                  ("duplicate_safe", "duplicate-safe holdout"),
                                  ("source_held_out", "source-publication-held-out")]:
                model, r2 = load_this_paper_headline(path, proto)
                table.append({
                    "study": "THIS PAPER (15-25-model benchmark, cluster-bootstrapped)",
                    "dataset": "151/439-row fully reconstructed table, same source as prior work",
                    "endpoint": endpoint, "headline_R2": r2, "protocol": label,
                    "best_model": model,
                })
    except FileNotFoundError:
        print("NOTE: run 05_full_model_benchmark.py first to fill in this project's own rows.")

    with open("data/prior_work_comparison_table.json", "w") as f:
        json.dump(table, f, indent=2)
    for row in table:
        print(row)
