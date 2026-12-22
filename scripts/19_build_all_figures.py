"""Build every figure from the already-computed analysis results.
"""
import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (
    load_json, savefig, panel_grid, clean, model_label, endpoint_label,
    protocol_label, MODEL_CATEGORY, CATEGORY_COLORS, CATEGORY_MARKERS,
    ENDPOINT_COLORS, PROTOCOL_COLORS,
)

ENDPOINTS = ["loading_capacity", "cell_viability"]
PROTOCOLS = ["random", "duplicate_safe", "source_held_out"]


# ---------------------------------------------------------------------
def fig_dataset_overview():
    fig = plt.figure(figsize=(11, 5))
    axes = panel_grid(fig, 2)
    rows = {"loading_capacity": 151, "cell_viability": 439}
    sources = {"loading_capacity": 89, "cell_viability": 38}
    unique_feat = {"loading_capacity": 123, "cell_viability": 357}
    for ax, ep in zip(axes, ENDPOINTS):
        vals = [rows[ep], sources[ep], unique_feat[ep]]
        labels = ["Nominal rows", "Distinct sources", "Unique feature\nvectors"]
        bars = ax.bar(labels, vals, color=["#999999", ENDPOINT_COLORS[ep], "#fdae61"],
                       edgecolor="black", linewidth=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, str(v),
                    ha="center", va="bottom", fontsize=10.5)
        ax.set_title(endpoint_label(ep))
        ax.set_ylabel("Count")
    fig.tight_layout()
    savefig(fig, "fig_dataset_overview.png")


# ---------------------------------------------------------------------
def fig_headline_benchmark():
    fig = plt.figure(figsize=(11, 9))
    axes = panel_grid(fig, 2)
    for ax, ep in zip(axes, ENDPOINTS):
        res = load_json(f"benchmark_results_{ep}.json")
        x = np.arange(len(PROTOCOLS))
        width = 0.03
        top_models = sorted(res.keys(),
                             key=lambda m: res[m].get("source_held_out", {}).get("R2_mean", -99),
                             reverse=True)[:8]
        offsets = np.linspace(-0.3, 0.3, len(top_models))
        for off, m in zip(offsets, top_models):
            means, los, his = [], [], []
            for p in PROTOCOLS:
                d = res[m].get(p, {})
                means.append(d.get("R2_mean", np.nan))
                los.append(d.get("R2_ci_lo", np.nan))
                his.append(d.get("R2_ci_hi", np.nan))
            means, los, his = np.array(means), np.array(los), np.array(his)
            err = np.vstack([means - los, his - means])
            ax.errorbar(x + off, means, yerr=err, fmt="o", markersize=5,
                        capsize=2, lw=1, label=model_label(m))
        ax.axhline(0, color="gray", ls=":", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels([protocol_label(p) for p in PROTOCOLS])
        ax.set_ylabel("R-squared (mean, 95% CI)")
        ax.set_title(endpoint_label(ep))
        ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")
    fig.tight_layout()
    savefig(fig, "fig_headline_benchmark.png")


# ---------------------------------------------------------------------
def fig_parity():
    fig = plt.figure(figsize=(11, 5))
    axes = panel_grid(fig, 2)
    for ax, ep in zip(axes, ENDPOINTS):
        d = load_json(f"{ep}_learning_curve_error.json")["error_analysis"]
        true, pred = np.array(d["parity_true"]), np.array(d["parity_pred"])
        ax.scatter(true, pred, s=28, alpha=0.65, color=ENDPOINT_COLORS[ep],
                   edgecolor="black", linewidth=0.3)
        lo, hi = min(true.min(), pred.min()), max(true.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], color="gray", ls="--", lw=1)
        ax.set_xlabel("Measured value")
        ax.set_ylabel("Predicted value")
        ax.set_title(f"{endpoint_label(ep)} (source-held-out)")
    fig.tight_layout()
    savefig(fig, "fig_parity_source_held_out.png")


# ---------------------------------------------------------------------
def fig_cumulative_error():
    fig = plt.figure(figsize=(11, 8))
    axes = panel_grid(fig, 2)
    for ax, ep in zip(axes, ENDPOINTS):
        d = load_json(f"{ep}_learning_curve_error.json")["error_analysis"]
        x, y = np.array(d["cdf_abs_error_sorted"]), np.array(d["cdf_y"])
        ax.plot(x, y, color=ENDPOINT_COLORS[ep], lw=2)
        ax.axhline(0.7, color="gray", ls=":", lw=1)
        ax.axhline(0.9, color="gray", ls=":", lw=1)
        ax.axvline(d["pct70_abs_error"], color="gray", ls=":", lw=1)
        ax.axvline(d["pct90_abs_error"], color="gray", ls=":", lw=1)
        ax.set_xlabel("Absolute error")
        ax.set_ylabel("Cumulative fraction of test rows")
        ax.set_title(endpoint_label(ep))
    fig.tight_layout(h_pad=3.0)
    savefig(fig, "fig_cumulative_error.png")


# ---------------------------------------------------------------------
def fig_leakage_degeneracy():
    fig = plt.figure(figsize=(11, 9))
    axes = panel_grid(fig, 4)

    # (a) leaked vs clean R2 under random split
    ax = axes[0]
    x = np.arange(len(ENDPOINTS))
    leaked, clean_r2 = [], []
    for ep in ENDPOINTS:
        d = load_json(f"{ep}_near_duplicate_leakage.json")["leaked_vs_clean_R2_under_random_split"]
        leaked.append(d["R2_on_leaked_test_rows_mean"])
        clean_r2.append(d["R2_on_clean_test_rows_mean"])
    w = 0.35
    ax.bar(x - w / 2, leaked, w, label="Rows with a duplicate in training", color="#d6604d")
    ax.bar(x + w / 2, clean_r2, w, label="Rows with no duplicate in training", color="#4393c3")
    ax.axhline(0, color="gray", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([endpoint_label(e) for e in ENDPOINTS])
    ax.set_ylabel("R-squared")
    ax.set_title("Leaked versus clean test rows")
    ax.legend(frameon=False, fontsize=9)

    # (b) effective sample size
    ax = axes[1]
    nominal = {"loading_capacity": 151, "cell_viability": 439}
    unique_feat = {"loading_capacity": 123, "cell_viability": 357}
    sources = {"loading_capacity": 89, "cell_viability": 38}
    w = 0.27
    xpos = np.arange(len(ENDPOINTS))
    ax.bar(xpos - w, [nominal[e] for e in ENDPOINTS], w, label="Nominal rows", color="#999999")
    ax.bar(xpos, [unique_feat[e] for e in ENDPOINTS], w, label="Unique feature vectors", color="#fdae61")
    ax.bar(xpos + w, [sources[e] for e in ENDPOINTS], w, label="Distinct sources", color="#2166ac")
    ax.set_xticks(xpos)
    ax.set_xticklabels([endpoint_label(e) for e in ENDPOINTS])
    ax.set_ylabel("Count")
    ax.set_title("Effective sample size, three ways")
    ax.legend(frameon=False, fontsize=8.5)

    # (c) feature degeneracy: fraction of rows in a true collision group
    ax = axes[2]
    frac_collision = []
    for ep in ENDPOINTS:
        d = load_json(f"{ep}_feature_degeneracy.json")
        frac_collision.append(d["fraction_rows_in_true_collision_groups"] * 100)
    ax.bar([endpoint_label(e) for e in ENDPOINTS], frac_collision,
           color=[ENDPOINT_COLORS[e] for e in ENDPOINTS], edgecolor="black", linewidth=0.6)
    ax.set_ylabel("Rows in a feature-collision group (%)")
    ax.set_title("Feature-encoding degeneracy")

    # (d) irreducible error floor as fraction of target variance
    ax = axes[3]
    frac_var = []
    for ep in ENDPOINTS:
        d = load_json(f"{ep}_feature_degeneracy.json")
        frac_var.append(d["irreducible_mse_as_fraction_of_total_target_variance"] * 100)
    ax.bar([endpoint_label(e) for e in ENDPOINTS], frac_var,
           color=[ENDPOINT_COLORS[e] for e in ENDPOINTS], edgecolor="black", linewidth=0.6)
    ax.set_ylabel("Irreducible variance from\nfeature collisions (%)")
    ax.set_title("Hard ceiling on achievable fit")

    fig.tight_layout()
    savefig(fig, "fig_leakage_and_degeneracy.png")


# ---------------------------------------------------------------------
def fig_shap_importance():
    fig = plt.figure(figsize=(11, 7))
    axes = panel_grid(fig, 2)
    for ax, ep in zip(axes, ENDPOINTS):
        d = load_json(f"{ep}_attribution_representation.json")
        feats = d["shap_top10_RandomForest"][:8][::-1]
        ax.barh([clean(f) for f in feats], range(1, len(feats) + 1),
                color=ENDPOINT_COLORS[ep], edgecolor="black", linewidth=0.5)
        ax.set_xlabel("Rank (SHAP mean |value|, higher bar = lower rank number)")
        ax.set_title(endpoint_label(ep))
    fig.tight_layout()
    savefig(fig, "fig_shap_importance.png")


# ---------------------------------------------------------------------
def fig_shap_interaction():
    for ep in ENDPOINTS:
        fig, ax = plt.subplots(figsize=(9.5, 8.5))
        d = load_json(f"{ep}_attribution_representation.json")["shap_interaction_heatmap_top15"]
        if "error" in d:
            ax.text(0.5, 0.5, "Not available for this endpoint", ha="center", va="center")
            ax.set_title(endpoint_label(ep))
            savefig(fig, f"fig_shap_interaction_{ep}.png")
            continue
        mat = np.array(d["matrix"])
        feats = [clean(f) for f in d["features"]]
        im = ax.imshow(mat, cmap="viridis")
        ax.set_xticks(range(len(feats)))
        ax.set_yticks(range(len(feats)))
        ax.set_xticklabels(feats, rotation=90, fontsize=9.5)
        ax.set_yticklabels(feats, fontsize=9.5)
        ax.set_title(endpoint_label(ep))
        plt.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        savefig(fig, f"fig_shap_interaction_{ep}.png")


# ---------------------------------------------------------------------
def fig_pdp_elasticity():
    fig = plt.figure(figsize=(11, 5))
    axes = panel_grid(fig, 2)
    for ax, ep in zip(axes, ENDPOINTS):
        d = load_json(f"{ep}_attribution_representation.json")["pdp_top_feature"]
        ax.plot(d["grid"], d["prediction"], color=ENDPOINT_COLORS[ep], lw=2, marker="o", markersize=3)
        ax.set_xlabel(f"{clean(d['feature'])} (scaled)")
        ax.set_ylabel("Predicted value")
        ax.set_title(f"Partial dependence, {endpoint_label(ep)}")
    fig.tight_layout()
    savefig(fig, "fig_partial_dependence.png")


# ---------------------------------------------------------------------
def fig_cross_model_agreement():
    fig = plt.figure(figsize=(11, 5))
    axes = panel_grid(fig, 2)
    for ax, ep in zip(axes, ENDPOINTS):
        d = load_json(f"{ep}_attribution_representation.json")["cross_model_importance_agreement"]
        pairs = [k.replace("_spearman", "") for k in d if k.endswith("_spearman")]
        vals = [d[f"{p}_spearman"] for p in pairs]
        labels = [p.replace("_vs_", " vs\n").replace("_", " ") for p in pairs]
        order = np.argsort(vals)
        ax.barh([labels[i] for i in order], [vals[i] for i in order],
                color=ENDPOINT_COLORS[ep], edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="gray", lw=1)
        ax.set_xlabel("Spearman rank correlation")
        ax.set_title(endpoint_label(ep))
    fig.tight_layout()
    savefig(fig, "fig_cross_model_agreement.png")


# ---------------------------------------------------------------------
def fig_representation(ep):
    d = load_json(f"{ep}_attribution_representation.json")["representation"]
    fig = plt.figure(figsize=(11, 9))
    axes = panel_grid(fig, 3)
    target = np.array(d["target"])
    for ax, key, name in zip(axes, ["pca_xy", "tsne_xy", "umap_xy"], ["PCA", "t-SNE", "UMAP"]):
        xy = np.array(d[key])
        sca = ax.scatter(xy[:, 0], xy[:, 1], c=target, cmap="viridis", s=22,
                          edgecolor="black", linewidth=0.2)
        ax.set_title(name)
        ax.set_xlabel(f"{name} 1")
        ax.set_ylabel(f"{name} 2")
    fig.colorbar(sca, ax=axes, shrink=0.7, label=endpoint_label(ep))
    savefig(fig, f"fig_representation_{ep}.png")


# ---------------------------------------------------------------------
def fig_leave_one_metal_out():
    fig = plt.figure(figsize=(11, 9))
    axes = panel_grid(fig, 2)
    for ax, ep in zip(axes, ENDPOINTS):
        d = load_json(f"{ep}_leave_one_metal_out.json")
        metals, r2s = [], []
        for m, v in d.items():
            if "skipped" in v:
                continue
            metals.append(m)
            r2s.append(v["RandomForest"]["R2"])
        order = np.argsort(r2s)
        metals = [metals[i] for i in order]
        r2s = [r2s[i] for i in order]
        colors = ["#d6604d" if v < 0 else "#4393c3" for v in r2s]
        ax.barh(metals, r2s, color=colors, edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="gray", lw=1)
        ax.set_xlabel("R-squared, metal held out entirely (Random Forest)")
        ax.set_title(endpoint_label(ep))
    fig.tight_layout()
    savefig(fig, "fig_leave_one_metal_out.png")


# ---------------------------------------------------------------------
def fig_robustness_subgroup():
    fig = plt.figure(figsize=(11, 9))
    axes = panel_grid(fig, 4)
    for i, ep in enumerate(ENDPOINTS):
        d = load_json(f"{ep}_robustness_subgroups.json")
        ax = axes[i]
        curve = d["robustness_noise_curve"]
        fracs = sorted(float(k) for k in curve)
        r2s = [curve[str(f) if str(f) in curve else f"{f}"]["R2"] for f in fracs]
        # keys may serialize as "0.0" etc; be defensive
        r2s = []
        for f in fracs:
            key = next(k for k in curve if abs(float(k) - f) < 1e-9)
            r2s.append(curve[key]["R2"])
        ax.plot([f * 100 for f in fracs], r2s, marker="o", color=ENDPOINT_COLORS[ep], lw=2)
        ax.set_xlabel("Injected noise (% of feature std)")
        ax.set_ylabel("R-squared")
        ax.set_title(f"Noise robustness, {endpoint_label(ep)}")

        ax2 = axes[i + 2]
        sub = d["subgroup_by_source_cluster_size"]
        names = [k.replace("_", " ") for k in sub if "skipped" not in sub[k]]
        vals = [sub[k]["R2"] for k in sub if "skipped" not in sub[k]]
        ax2.bar(names, vals, color=["#d6604d" if v < 0 else "#4393c3" for v in vals],
                edgecolor="black", linewidth=0.6)
        ax2.axhline(0, color="gray", lw=1)
        ax2.set_ylabel("R-squared")
        ax2.set_title(f"Thin versus thick sources, {endpoint_label(ep)}")
    fig.tight_layout()
    savefig(fig, "fig_robustness_and_subgroups.png")


# ---------------------------------------------------------------------
def fig_bias_variance_hyperparam():
    fig = plt.figure(figsize=(11, 9))
    axes = panel_grid(fig, 4)
    for i, ep in enumerate(ENDPOINTS):
        d = load_json(f"{ep}_bv_hp_pareto.json")
        ax = axes[i]
        bv = d["bias_variance_decomposition"]
        ax.bar(["Bias squared", "Variance"], [bv["bias_squared"], bv["variance"]],
               color=["#d6604d", "#4393c3"], edgecolor="black", linewidth=0.6)
        ax.set_ylabel("Contribution to squared error")
        ax.set_title(f"{endpoint_label(ep)}: {bv['regime']}")

        ax2 = axes[i + 2]
        hp = d["hyperparameter_sweep"]["grid"]
        depths = sorted(set(int(k.split("_")[0].replace("depth", "")) for k in hp))
        nests = sorted(set(int(k.split("_")[1].replace("nest", "")) for k in hp))
        mat = np.array([[hp[f"depth{dd}_nest{nn}"] for nn in nests] for dd in depths])
        im = ax2.imshow(mat, cmap="coolwarm", aspect="auto")
        ax2.set_xticks(range(len(nests)))
        ax2.set_xticklabels(nests)
        ax2.set_yticks(range(len(depths)))
        ax2.set_yticklabels(depths)
        ax2.set_xlabel("Number of trees")
        ax2.set_ylabel("Tree depth")
        ax2.set_title(f"Hyperparameter sweep, {endpoint_label(ep)}")
        plt.colorbar(im, ax=ax2, fraction=0.046, label="R-squared")
    fig.tight_layout()
    savefig(fig, "fig_bias_variance_hyperparameter.png")


# ---------------------------------------------------------------------
def fig_pareto_frontier():
    fig = plt.figure(figsize=(11, 9))
    axes = panel_grid(fig, 2)
    for ax, ep in zip(axes, ENDPOINTS):
        d = load_json(f"{ep}_bv_hp_pareto.json")["pareto_frontier"]
        models = list(d.keys())
        times = np.array([d[m]["fit_time_s"] for m in models])
        r2s = np.array([d[m]["R2"] for m in models])
        cats = np.array([MODEL_CATEGORY.get(m, "Other") for m in models])

        order = np.argsort(times)
        times_s, r2_s = times[order], r2s[order]
        pareto_mask = np.zeros(len(times_s), dtype=bool)
        best_so_far = -np.inf
        for i in range(len(times_s)):
            if r2_s[i] > best_so_far:
                pareto_mask[i] = True
                best_so_far = r2_s[i]

        xmin, xmax = max(times.min() * 0.6, 1e-3), times.max() * 1.6
        ymin, ymax = r2s.min() - 0.1, r2s.max() + 0.1
        ft, fr = times_s[pareto_mask], r2_s[pareto_mask]
        fx = np.concatenate([[xmin], ft, [xmax]])
        fy = np.concatenate([[fr[0]], fr, [fr[-1]]])
        ax.fill_between(fx, ymin, fy, step="post", color="#9ecae1", alpha=0.35, zorder=1,
                         label="Achievable region (Pareto frontier)")
        ax.step(fx, fy, where="post", color="#2166ac", lw=2.0, zorder=2)
        ax.axhline(0, color="gray", lw=1, ls=":", zorder=1)

        for cat in set(cats):
            m = cats == cat
            ax.scatter(times[m], r2s[m], s=90, marker=CATEGORY_MARKERS.get(cat, "o"),
                       color=CATEGORY_COLORS.get(cat, "#333333"), edgecolor="black",
                       linewidth=0.7, zorder=3, label=cat)
        ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("Training time (seconds, log scale)")
        ax.set_ylabel("R-squared (random split)")
        ax.set_title(endpoint_label(ep))
        ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    savefig(fig, "fig_pareto_frontier.png")


# ---------------------------------------------------------------------
def sensitivity_cone(ax, x0, y0, z0, height, radius=0.28, n_theta=36, color="#4393c3", alpha=0.92, zorder=5):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    theta = np.linspace(0, 2 * np.pi, n_theta)
    xs = x0 + radius * np.cos(theta)
    ys = y0 + radius * np.sin(theta)
    apex = (x0, y0, z0 + height)
    side = [[(xs[i], ys[i], z0), (xs[i + 1], ys[i + 1], z0), apex] for i in range(n_theta - 1)]
    base = [(xs[i], ys[i], z0) for i in range(n_theta)]
    poly = Poly3DCollection(side + [base], facecolor=color, edgecolor="#333333",
                             linewidths=0.15, alpha=alpha, zorder=zorder)
    ax.add_collection3d(poly)


def fig_sensitivity():
    fig = plt.figure(figsize=(13, 7.2))
    Y0, Y1 = 0.0, 2.2
    for panel_idx, ep in enumerate(ENDPOINTS):
        ax = fig.add_subplot(1, 2, panel_idx + 1, projection="3d")
        ax.computed_zorder = False
        d = load_json(f"{ep}_sensitivity.json")["sobol_indices"]
        feats = sorted(d["ST_top15"].keys(), key=lambda k: -abs(d["ST_top15"][k]))[:6]
        s1 = {f: d["S1_top15"][f] for f in feats}
        st = {f: d["ST_top15"][f] for f in feats}
        n = len(feats)
        xx, yy = np.meshgrid([-0.6, n - 0.4], [Y0 - 0.9, Y1 + 0.9])
        ax.plot_surface(xx, yy, np.zeros_like(xx), color="#dddddd", alpha=0.25, zorder=0)
        vals = [s1[f] for f in feats] + [st[f] for f in feats]
        vmin, vmax = min(0.0, min(vals)), max(0.0, max(vals))
        zspan = max(vmax - vmin, 0.05)
        clearance = 0.09 * zspan
        for i, feat in enumerate(feats):
            for j, y0, (idx_dict, color) in [(0, Y0, (s1, "#4393c3")), (1, Y1, (st, "#d6604d"))]:
                v = idx_dict[feat]
                sensitivity_cone(ax, i, y0, 0.0, v, radius=0.22, color=color)
                z_text = v + clearance if v >= 0 else v - clearance
                ax.text(i, y0, z_text, f"{v:.2f}",
                        ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=7, zorder=100)
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylim(Y0 - 0.9, Y1 + 0.9)
        ax.set_zlim(vmin - 1.8 * clearance, vmax + 1.8 * clearance)
        ax.set_xticks(range(n))
        ax.set_xticklabels([clean(f) for f in feats], rotation=25, ha="right", fontsize=6.5)
        ax.set_yticks([Y0, Y1])
        ax.set_yticklabels(["first-order", "total-order"], fontsize=7)
        ax.set_zlabel("Sobol index", fontsize=8)
        ax.set_title(endpoint_label(ep), fontsize=9.5)
        ax.xaxis.pane.set_visible(False)
        ax.yaxis.pane.set_visible(False)
        ax.zaxis.pane.set_visible(False)
        ax.grid(False)
        ax.view_init(elev=22, azim=-55)
    fig.tight_layout()
    savefig(fig, "fig_sobol_sensitivity.png")


# ---------------------------------------------------------------------
def fig_physics_baseline():
    d = load_json("physics_baseline_results.json")
    res = load_json("benchmark_results_cell_viability.json")
    best_ml_r2 = max(res[m].get("random", {}).get("R2_mean", -99) for m in res)
    fig, ax = plt.subplots(figsize=(6, 5))
    labels = ["Best ML model\n(random split)", "Hill dose-response\nmodel (literature form)"]
    rmses = [None, d["hill_equation_RMSE_pct_viability"]]
    best_mae = None
    r2bar = [best_ml_r2]
    ax.bar(["Best ML model,\nrandom split (R-squared)"], [best_ml_r2], color="#2166ac",
           edgecolor="black", linewidth=0.6)
    ax.set_ylabel("R-squared")
    ax2 = ax.twinx()
    ax2.bar(["Hill dose-response\nmodel (RMSE, points)"], [d["hill_equation_RMSE_pct_viability"]],
            color="#d6604d", edgecolor="black", linewidth=0.6)
    ax2.set_ylabel("RMSE (percentage points of viability)")
    ax.set_title("Cell viability: machine learning versus a\nliterature dose-response formula")
    fig.tight_layout()
    savefig(fig, "fig_physics_baseline.png")


# ---------------------------------------------------------------------
def fig_learning_curve():
    fig = plt.figure(figsize=(11, 5))
    axes = panel_grid(fig, 2)
    for ax, ep in zip(axes, ENDPOINTS):
        d = load_json(f"{ep}_learning_curve_error.json")["learning_curve"]
        fracs = sorted(float(k) for k in d)
        means, stds = [], []
        for f in fracs:
            key = next(k for k in d if abs(float(k) - f) < 1e-9)
            means.append(d[key]["mean_R2"])
            stds.append(d[key]["std_R2"])
        means, stds = np.array(means), np.array(stds)
        ax.plot([f * 100 for f in fracs], means, marker="o", color=ENDPOINT_COLORS[ep], lw=2)
        ax.fill_between([f * 100 for f in fracs], means - stds, means + stds,
                         color=ENDPOINT_COLORS[ep], alpha=0.2)
        ax.set_xlabel("Training-set fraction used (%)")
        ax.set_ylabel("R-squared (source-held-out)")
        ax.set_title(endpoint_label(ep))
    fig.tight_layout()
    savefig(fig, "fig_learning_curve.png")


# ---------------------------------------------------------------------
def fig_uncertainty_calibration():
    fig = plt.figure(figsize=(11, 9))
    axes = panel_grid(fig, 4)
    for i, ep in enumerate(ENDPOINTS):
        d = load_json(f"{ep}_uncertainty_calibration.json")
        methods = list(d["random_split"].keys())

        ax = axes[i]
        x = np.arange(len(methods))
        w = 0.35
        cov_r = [d["random_split"][m].get("empirical_coverage_at_nominal_95pct", np.nan) for m in methods]
        cov_s = [d["source_held_out"][m].get("empirical_coverage_at_nominal_95pct", np.nan) for m in methods]
        ax.bar(x - w / 2, cov_r, w, label="Random split", color="#999999")
        ax.bar(x + w / 2, cov_s, w, label="Source-held-out", color="#2166ac")
        ax.axhline(0.95, color="black", ls="--", lw=1, label="Nominal target")
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace("_", " ") for m in methods], fontsize=8.5)
        ax.set_ylabel("Empirical coverage")
        ax.set_title(f"Calibration, {endpoint_label(ep)}")
        ax.legend(frameon=False, fontsize=8)

        ax2 = axes[i + 2]
        use_r = [d["random_split"][m].get("spearman_uncertainty_vs_abs_error", np.nan) for m in methods]
        use_s = [d["source_held_out"][m].get("spearman_uncertainty_vs_abs_error", np.nan) for m in methods]
        ax2.bar(x - w / 2, use_r, w, label="Random split", color="#999999")
        ax2.bar(x + w / 2, use_s, w, label="Source-held-out", color="#2166ac")
        ax2.axhline(0, color="black", lw=1)
        ax2.set_xticks(x)
        ax2.set_xticklabels([m.replace("_", " ") for m in methods], fontsize=8.5)
        ax2.set_ylabel("Spearman correlation,\nuncertainty vs error")
        ax2.set_title(f"Usefulness, {endpoint_label(ep)}")
        ax2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    savefig(fig, "fig_uncertainty_calibration.png")


# ---------------------------------------------------------------------
def fig_prior_work_comparison():
    table = load_json("prior_work_comparison_table.json")
    fig = plt.figure(figsize=(11, 9))
    axes = panel_grid(fig, 2)
    for ax, ep_key, ep_label in zip(axes, ["loading capacity", "cell viability"],
                                     ["Drug loading capacity", "Cell viability"]):
        rows = [r for r in table if r["endpoint"] == ep_key]
        labels, vals, colors = [], [], []
        for r in rows:
            v = r["headline_R2"]
            if isinstance(v, str):
                continue
            study_short = r["study"].split(" (")[0].split(",")[0]
            if study_short.startswith("THIS PAPER"):
                study_short = f"This study\n({r['protocol']})"
            else:
                study_short = f"{study_short}\n({r['protocol']})"
            labels.append(study_short)
            vals.append(v)
            colors.append("#2166ac" if "This study" in study_short else "#999999")
        y = np.arange(len(labels))
        ax.barh(y, vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="gray", lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Reported R-squared")
        ax.set_title(ep_label)
    fig.tight_layout()
    savefig(fig, "fig_prior_work_comparison.png")


if __name__ == "__main__":
    fig_dataset_overview()
    fig_headline_benchmark()
    fig_parity()
    fig_cumulative_error()
    fig_leakage_degeneracy()
    fig_shap_importance()
    fig_shap_interaction()
    fig_pdp_elasticity()
    fig_cross_model_agreement()
    fig_representation("loading_capacity")
    fig_representation("cell_viability")
    fig_leave_one_metal_out()
    fig_robustness_subgroup()
    fig_bias_variance_hyperparam()
    fig_pareto_frontier()
    fig_sensitivity()
    fig_physics_baseline()
    fig_learning_curve()
    fig_uncertainty_calibration()
    fig_prior_work_comparison()
    print("All figures built.")
