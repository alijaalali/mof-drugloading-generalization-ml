# Generalization Benchmark for Metal-Organic Framework Drug-Delivery Data

This repository benchmarks 26 machine-learning model families against two
compiled metal-organic framework (MOF) drug-delivery datasets (drug loading
capacity and cell viability), under three validation protocols: a plain
random split, a duplicate-aware split, and a split that holds out entire
source publications with a cluster bootstrap.

## Data

- `data/wang2024_loading_capacity_FULL_reconstructed.csv` -- 151 rows, 110
  binary features (metal node, organic linker, functional group, and drug
  molecular-fingerprint indicators), drug-loading-capacity target, and the
  source-publication citation for each row.
- `data/wang2024_cell_viability_FULL_reconstructed.csv` -- 439 rows, 21
  binary features plus 4 continuous covariates (zeta potential, particle
  size, exposure time, concentration), cell-viability target, and the
  source-publication citation for each row.

Both tables were extracted directly from their original published
supplementary data and independently validated against known chemistry
(every row's metal/linker indicators were checked against the real
composition of well-known frameworks).

## Pipeline order

1. `02_wang2024_source_audit.py`, `03_reconstruct_full_tables.py` --
   data extraction and reconstruction.
2. `01_liu2022_source_audit.py`, `04_prepare_datasets.py` -- dataset
   loading and an independent duplication check.
3. `05_full_model_benchmark.py` -- the main 26-model, three-protocol
   benchmark.
4. `06_attribution_and_representation.py` through `18_feature_degeneracy_analysis.py` --
   the full diagnostic suite (feature attribution, sensitivity analysis,
   leave-one-metal-out extrapolation, robustness, bias-variance
   decomposition, a literature dose-response baseline, uncertainty
   calibration, near-duplicate leakage, and feature-encoding degeneracy).
5. `22_all_model_learning_curve_and_parity.py` -- extends the learning-curve
   and parity analysis from one representative model to every one of the
   26 benchmarked model families.
6. `19_build_all_figures.py`, `23_all_models_learning_curve_figure.py`,
   `24_all_models_parity_figures.py`, `20_graphical_abstract.py`,
   `20b_graphical_abstract_version2.py` -- figure generation.
7. `13_formula_table_catalog.py`, `21_build_si_formula_table.py` -- the
   model/metric/method formula reference table.

`plot_common.py` and `wang2024_dataset.py` are shared helper modules.

## Requirements

Python 3.11, scikit-learn, XGBoost, LightGBM, CatBoost, SHAP, PyTorch,
UMAP-learn, SciPy, NumPy, pandas, Matplotlib.

## License

Code is provided as-is for reproducibility. The underlying data originate
from the cited published sources; consult those sources for their own
licensing terms.
