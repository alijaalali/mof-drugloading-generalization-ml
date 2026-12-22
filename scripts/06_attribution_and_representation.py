"""Run feature attribution (SHAP, permutation importance, partial dependence, elasticity), cross-model agreement analysis, and PCA/t-SNE/UMAP representation analysis on the MOF datasets.
"""
import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wang2024_dataset import build_loading_capacity_xy, build_cell_viability_xy

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import shap


def top_k_jaccard(rank_a, rank_b, k=10):
    a, b = set(rank_a[:k]), set(rank_b[:k])
    return len(a & b) / len(a | b)


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def run_endpoint(name, cols, X, y, out_prefix):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    n_test = max(1, int(round(len(y) * 0.2)))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    Xtr, Xte = X[train_idx], X[test_idx]
    ytr, yte = y[train_idx], y[test_idx]
    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    results = {"endpoint": name,
               "attribution_honesty_caveat":
               "SHAP/permutation-importance results are consistent with, "
               "not proof of, the underlying physical/chemical mechanism."}

    # --- Fit 4 independent models for cross-model agreement (item 7) ---
    rf = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=0, n_jobs=-1).fit(Xtr_s, ytr)
    xgbm = xgb.XGBRegressor(n_estimators=300, max_depth=4, verbosity=0, random_state=0).fit(Xtr_s, ytr)
    lgbm = lgb.LGBMRegressor(n_estimators=300, max_depth=4, verbosity=-1, random_state=0,
                              min_child_samples=5).fit(Xtr_s, ytr)
    lasso = Lasso(alpha=0.01, max_iter=20000).fit(Xtr_s, ytr)

    # Permutation importance for each (model-agnostic, independent of SHAP)
    from sklearn.inspection import permutation_importance
    perm_rankings = {}
    for mname, m in [("RandomForest", rf), ("XGBoost", xgbm), ("LightGBM", lgbm), ("Lasso", lasso)]:
        pi = permutation_importance(m, Xte_s, yte, n_repeats=20, random_state=0, n_jobs=-1)
        order = np.argsort(-pi.importances_mean)
        perm_rankings[mname] = [cols[i] for i in order]
    results["permutation_importance_top10"] = {k: v[:10] for k, v in perm_rankings.items()}

    # Cross-model agreement: pairwise Spearman on full importance vectors + Jaccard top-10
    import itertools
    agreement = {}
    imp_vectors = {}
    for mname, m in [("RandomForest", rf), ("XGBoost", xgbm), ("LightGBM", lgbm)]:
        pi = permutation_importance(m, Xte_s, yte, n_repeats=20, random_state=0, n_jobs=-1)
        imp_vectors[mname] = pi.importances_mean
    # Lasso: use |coef| as its "importance"
    imp_vectors["Lasso"] = np.abs(lasso.coef_)
    for a, b in itertools.combinations(imp_vectors, 2):
        agreement[f"{a}_vs_{b}_spearman"] = spearman(imp_vectors[a], imp_vectors[b])
        agreement[f"{a}_vs_{b}_top10_jaccard"] = top_k_jaccard(
            perm_rankings[a], perm_rankings[b], k=10)
    results["cross_model_importance_agreement"] = agreement

    # --- SHAP (TreeExplainer) for the RF model ---
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(Xte_s)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_order = np.argsort(-mean_abs_shap)
    results["shap_top10_RandomForest"] = [cols[i] for i in shap_order[:10]]

    # --- PDP + elasticity for the single top SHAP feature ---
    top_feat_idx = int(shap_order[0])
    top_feat_name = cols[top_feat_idx]
    grid = np.linspace(Xtr_s[:, top_feat_idx].min(), Xtr_s[:, top_feat_idx].max(), 15)
    pdp_vals = []
    base = Xtr_s.mean(axis=0, keepdims=True).repeat(len(grid), axis=0)
    base[:, top_feat_idx] = grid
    pdp_vals = rf.predict(base)
    results["pdp_top_feature"] = {"feature": top_feat_name,
                                   "grid": grid.tolist(), "prediction": pdp_vals.tolist()}
    # elasticity: % change in prediction for a +20% change in the (unscaled) feature,
    # evaluated at the feature's mean, for a continuous feature only (skip for a
    # pure binary one-hot flag, where "+20%" is not a meaningful operation)
    raw_mean = X[:, top_feat_idx].mean()
    if raw_mean != 0 and set(np.unique(X[:, top_feat_idx])) - {0.0, 1.0}:
        delta = 0.2 * raw_mean
        x_lo = Xtr_s.mean(axis=0, keepdims=True).copy()
        x_hi = x_lo.copy()
        # move in RAW units then rescale consistently via the same scaler
        raw_base = scaler.inverse_transform(x_lo)
        raw_base_hi = raw_base.copy()
        raw_base_hi[0, top_feat_idx] += delta
        x_lo_s = scaler.transform(raw_base)
        x_hi_s = scaler.transform(raw_base_hi)
        pred_lo = rf.predict(x_lo_s)[0]
        pred_hi = rf.predict(x_hi_s)[0]
        pct_change = (pred_hi - pred_lo) / abs(pred_lo) * 100 if pred_lo != 0 else float("nan")
        results["elasticity_top_feature"] = {"feature": top_feat_name,
                                              "pct_change_prediction_for_plus20pct_feature": pct_change}
    else:
        results["elasticity_top_feature"] = {
            "feature": top_feat_name,
            "note": "top feature is binary one-hot; a +20% elasticity is not meaningful, skipped honestly"}

    # --- SHAP pairwise interaction heatmap (tree model only, item 4/22) ---
    try:
        interaction_values = explainer.shap_interaction_values(Xte_s[:min(40, len(Xte_s))])
        mean_abs_interaction = np.abs(interaction_values).mean(axis=0)
        top_n = min(15, len(cols))
        top_idx = shap_order[:top_n]
        sub = mean_abs_interaction[np.ix_(top_idx, top_idx)]
        results["shap_interaction_heatmap_top15"] = {
            "features": [cols[i] for i in top_idx],
            "matrix": sub.tolist(),
        }
    except Exception as e:
        results["shap_interaction_heatmap_top15"] = {"error": str(e)}

    # --- Representation / latent-space analysis (PCA, t-SNE, UMAP) ---
    Xall_s = scaler.transform(X)
    pca = PCA(n_components=2, random_state=0).fit_transform(Xall_s)
    tsne = TSNE(n_components=2, random_state=0, perplexity=min(30, len(y) // 4)).fit_transform(Xall_s)
    um = umap.UMAP(n_components=2, random_state=0).fit_transform(Xall_s)
    results["representation"] = {
        "pca_xy": pca.tolist(), "tsne_xy": tsne.tolist(), "umap_xy": um.tolist(),
        "target": y.tolist(),
    }

    with open(f"data/{out_prefix}_attribution_representation.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"{name}: saved data/{out_prefix}_attribution_representation.json")
    print(f"  SHAP top-5 ({', '.join(results['shap_top10_RandomForest'][:5])})")
    print(f"  cross-model agreement: {agreement}")


if __name__ == "__main__":
    lc_cols, lc_X, lc_y, _ = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    cv_cols, cv_X, cv_y, _ = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    run_endpoint("Loading capacity", lc_cols, lc_X, lc_y, "loading_capacity")
    run_endpoint("Cell viability", cv_cols, cv_X, cv_y, "cell_viability")
