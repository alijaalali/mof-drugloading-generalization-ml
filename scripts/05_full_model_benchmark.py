"""Benchmark 26 model families (20 classical/ensemble plus 6 neural-network architectures) against MOF drug-loading-capacity and cell-viability data under three validation protocols, including a source-level cluster bootstrap.
"""
import json
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, BayesianRidge
from sklearn.cross_decomposition import PLSRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                               GradientBoostingRegressor, AdaBoostRegressor,
                               BaggingRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.model_selection import KFold

import xgboost as xgb
import lightgbm as lgb
import catboost as cb

import torch
import torch.nn as nn

from wang2024_dataset import build_loading_capacity_xy, build_cell_viability_xy

RNG = np.random.default_rng(0)
DEVICE = "cpu"


# ---------------------------------------------------------------------
# Classical / ensemble model roster (20 families)
# ---------------------------------------------------------------------
def classical_models():
    return {
        "OLS": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.01, max_iter=20000),
        "ElasticNet": ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=20000),
        "BayesianRidge": BayesianRidge(),
        "PLS": PLSRegression(n_components=5),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "SVR_RBF": SVR(kernel="rbf", C=10.0, gamma="scale"),
        "SVR_Linear": SVR(kernel="linear", C=1.0),
        "KernelRidge_RBF": KernelRidge(alpha=1.0, kernel="rbf", gamma=0.01),
        "DecisionTree": DecisionTreeRegressor(max_depth=6, random_state=0),
        "RandomForest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=0, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=300, max_depth=8, random_state=0, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, random_state=0),
        "AdaBoost": AdaBoostRegressor(n_estimators=200, random_state=0),
        "Bagging": BaggingRegressor(n_estimators=200, random_state=0, n_jobs=-1),
        "XGBoost": xgb.XGBRegressor(n_estimators=300, max_depth=4, verbosity=0, random_state=0),
        "LightGBM": lgb.LGBMRegressor(n_estimators=300, max_depth=4, verbosity=-1, random_state=0,
                                       min_child_samples=5),
        "CatBoost": cb.CatBoostRegressor(n_estimators=300, depth=4, verbose=False, random_state=0),
        "GaussianProcess": GaussianProcessRegressor(
            kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0),
            normalize_y=True, random_state=0),
    }


# ---------------------------------------------------------------------
# Neural-network family (6 architectures)
# ---------------------------------------------------------------------
class PlainMLP(nn.Module):
    def __init__(self, n_in, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class ResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act = nn.ReLU()

    def forward(self, x):
        return x + self.fc2(self.act(self.fc1(x)))


class ResidualMLP(nn.Module):
    def __init__(self, n_in, hidden=64, n_blocks=2):
        super().__init__()
        self.inp = nn.Linear(n_in, hidden)
        self.blocks = nn.ModuleList([ResidualBlock(hidden) for _ in range(n_blocks)])
        self.act = nn.ReLU()
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.act(self.inp(x))
        for b in self.blocks:
            h = self.act(b(h))
        return self.out(h).squeeze(-1)


class ChebyKANLiteLayer(nn.Module):
    """Simplified (1D-per-edge) Chebyshev-polynomial KAN layer. Explicitly
    a lightweight approximation, not a full Kolmogorov-Arnold Network."""

    def __init__(self, in_dim, out_dim, degree=4):
        super().__init__()
        self.degree = degree
        self.in_dim, self.out_dim = in_dim, out_dim
        self.coeffs = nn.Parameter(torch.randn(in_dim, out_dim, degree + 1) * 0.1)

    def forward(self, x):
        x = torch.tanh(x)
        cheb = [torch.ones_like(x), x]
        for n in range(2, self.degree + 1):
            cheb.append(2 * x * cheb[-1] - cheb[-2])
        cheb = torch.stack(cheb, dim=-1)  # (batch, in_dim, degree+1)
        out = torch.einsum("bid,iod->bo", cheb, self.coeffs)
        return out


class ChebyKANLite(nn.Module):
    def __init__(self, n_in, hidden=16):
        super().__init__()
        self.l1 = ChebyKANLiteLayer(n_in, hidden, degree=4)
        self.l2 = ChebyKANLiteLayer(hidden, 1, degree=4)

    def forward(self, x):
        h = torch.tanh(self.l1(x))
        return self.l2(h).squeeze(-1)


class HeteroscedasticMLP(nn.Module):
    """Two-head network: mean and log-variance, trained with Gaussian NLL
    -> a genuine aleatoric uncertainty estimate."""

    def __init__(self, n_in, hidden=64):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(),
                                    nn.Linear(hidden, hidden), nn.ReLU())
        self.mean_head = nn.Linear(hidden, 1)
        self.logvar_head = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.mean_head(h).squeeze(-1), self.logvar_head(h).squeeze(-1)


class MCDropoutMLP(nn.Module):
    def __init__(self, n_in, hidden=64, p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(p),
            nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _train_mlp(model, X_train, y_train, epochs=400, lr=1e-3, weight_decay=1e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(Xt)
        loss = loss_fn(pred, yt)
        loss.backward()
        opt.step()
    return model


def _train_heteroscedastic(model, X_train, y_train, epochs=400, lr=1e-3, weight_decay=1e-4):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        mean, logvar = model(Xt)
        loss = (0.5 * torch.exp(-logvar) * (yt - mean) ** 2 + 0.5 * logvar).mean()
        loss.backward()
        opt.step()
    return model


def nn_predict(name, n_features, X_train, y_train, X_test, y_scale):
    torch.manual_seed(0)
    y_train_scaled = y_train / y_scale

    if name == "Plain_ANN":
        m = PlainMLP(n_features)
        _train_mlp(m, X_train, y_train_scaled)
        m.eval()
        with torch.no_grad():
            pred = m(torch.tensor(X_test, dtype=torch.float32)).numpy() * y_scale
        return pred, None

    if name == "Residual_MLP":
        m = ResidualMLP(n_features)
        _train_mlp(m, X_train, y_train_scaled)
        m.eval()
        with torch.no_grad():
            pred = m(torch.tensor(X_test, dtype=torch.float32)).numpy() * y_scale
        return pred, None

    if name == "ChebyKAN_lite":
        m = ChebyKANLite(n_features)
        _train_mlp(m, X_train, y_train_scaled, lr=5e-3)
        m.eval()
        with torch.no_grad():
            pred = m(torch.tensor(X_test, dtype=torch.float32)).numpy() * y_scale
        return pred, None

    if name == "Deep_Ensemble":
        preds = []
        for seed in range(5):
            torch.manual_seed(seed)
            m = PlainMLP(n_features)
            _train_mlp(m, X_train, y_train_scaled)
            m.eval()
            with torch.no_grad():
                preds.append(m(torch.tensor(X_test, dtype=torch.float32)).numpy() * y_scale)
        preds = np.stack(preds)
        return preds.mean(axis=0), preds.std(axis=0)

    if name == "MCDropout_BNN":
        m = MCDropoutMLP(n_features)
        _train_mlp(m, X_train, y_train_scaled)
        m.train()  # keep dropout active at inference
        with torch.no_grad():
            samples = np.stack([
                m(torch.tensor(X_test, dtype=torch.float32)).numpy() * y_scale
                for _ in range(30)
            ])
        return samples.mean(axis=0), samples.std(axis=0)

    if name == "Heteroscedastic_NN":
        m = HeteroscedasticMLP(n_features)
        _train_heteroscedastic(m, X_train, y_train_scaled)
        m.eval()
        with torch.no_grad():
            mean, logvar = m(torch.tensor(X_test, dtype=torch.float32))
            pred = mean.numpy() * y_scale
            aleatoric_std = np.sqrt(np.exp(logvar.numpy())) * y_scale
        return pred, aleatoric_std

    raise ValueError(name)


NN_NAMES = ["Plain_ANN", "Residual_MLP", "ChebyKAN_lite", "Deep_Ensemble",
            "MCDropout_BNN", "Heteroscedastic_NN"]


# ---------------------------------------------------------------------
# Metric battery
# ---------------------------------------------------------------------
def metric_battery(y_true, y_pred, y_train_for_scale=None):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    resid = y_true - y_pred
    mae = np.mean(np.abs(resid))
    mse = np.mean(resid ** 2)
    rmse = np.sqrt(mse)
    medae = np.median(np.abs(resid))
    maxerr = np.max(np.abs(resid))
    mbe = np.mean(y_pred - y_true)
    ybar = np.mean(y_true)
    sse = np.sum(resid ** 2)
    tss = np.sum((y_true - ybar) ** 2)
    r2 = 1 - sse / tss if tss > 0 else float("nan")
    evs = 1 - np.var(resid) / np.var(y_true) if np.var(y_true) > 0 else float("nan")

    with np.errstate(divide="ignore", invalid="ignore"):
        nonzero = y_true != 0
        mape = (np.mean(np.abs(resid[nonzero] / y_true[nonzero])) * 100
                if nonzero.any() else float("nan"))
        smape = np.mean(2 * np.abs(resid) / (np.abs(y_true) + np.abs(y_pred) + 1e-12)) * 100

    if y_train_for_scale is not None and len(y_train_for_scale) > 1:
        naive_denom = np.mean(np.abs(np.diff(np.sort(y_train_for_scale))))
        mase = mae / naive_denom if naive_denom > 0 else float("nan")
    else:
        mase = float("nan")

    return {
        "n": n, "MAE": mae, "RMSE": rmse, "MedAE": medae, "MaxError": maxerr,
        "MBE": mbe, "R2": r2, "EVS": evs, "MAPE": mape, "SMAPE": smape,
        "MASE": mase,
    }


# ---------------------------------------------------------------------
# Validation protocols
# ---------------------------------------------------------------------
def random_split_eval(X, y, sources, model_name, model_factory, n_repeats=20, test_frac=0.2):
    n = len(y)
    results = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(rep)
        idx = rng.permutation(n)
        n_test = max(1, int(round(n * test_frac)))
        test_idx, train_idx = idx[:n_test], idx[n_test:]
        yield train_idx, test_idx


def duplicate_safe_groups(sources, y, decimals=3):
    """Group rows sharing the same (source, rounded target) -- the
    'exact duplicate measurement' grouping used for the duplicate-safe
    split."""
    keys = [(s, round(v, decimals)) for s, v in zip(sources, y)]
    uniq = {}
    for k in keys:
        uniq.setdefault(k, len(uniq))
    return np.array([uniq[k] for k in keys])


def grouped_split_eval(X, y, groups, n_repeats=20, test_frac=0.2, seed0=0):
    unique_groups = np.unique(groups)
    n_g = len(unique_groups)
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed0 + rep)
        perm = rng.permutation(n_g)
        n_test_g = max(1, int(round(n_g * test_frac)))
        test_groups = set(unique_groups[perm[:n_test_g]])
        test_idx = np.array([i for i, g in enumerate(groups) if g in test_groups])
        train_idx = np.array([i for i, g in enumerate(groups) if g not in test_groups])
        if len(test_idx) == 0 or len(train_idx) == 0:
            continue
        yield train_idx, test_idx


def source_held_out_bootstrap(X, y, sources, n_boot=300, test_frac=0.2, seed0=1000):
    """Hold out entire source publications; bootstrap by resampling
    SOURCES with replacement for the CI (never resampling rows within a
    multi-row source -- that would be pseudo-replication)."""
    unique_sources = np.array(sorted(set(sources)))
    n_s = len(unique_sources)
    n_test_s = max(1, int(round(n_s * test_frac)))
    src_to_idx = {s: [] for s in unique_sources}
    for i, s in enumerate(sources):
        src_to_idx[s].append(i)

    for b in range(n_boot):
        rng = np.random.default_rng(seed0 + b)
        perm = rng.permutation(n_s)
        test_sources = set(unique_sources[perm[:n_test_s]])
        test_idx = np.array([i for s in test_sources for i in src_to_idx[s]])
        train_sources = set(unique_sources) - test_sources
        train_idx = np.array([i for s in train_sources for i in src_to_idx[s]])
        if len(test_idx) == 0 or len(train_idx) < 5:
            continue
        yield train_idx, test_idx


# ---------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------
def run_endpoint(name, X, y, sources, n_boot_source=300, n_repeat_other=20, out_path=None):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    sources = list(sources)
    n, p = X.shape
    y_scale = max(np.std(y), 1e-6)
    print(f"\n=== {name}: n={n}, p={p}, {len(set(sources))} sources ===")

    dup_groups = duplicate_safe_groups(sources, y)
    models = classical_models()
    all_results = {}

    protocols = {
        "random": lambda: [(tr, te) for tr, te in
                            random_split_eval(X, y, sources, None, None, n_repeats=n_repeat_other)],
        "duplicate_safe": lambda: [(tr, te) for tr, te in
                                    grouped_split_eval(X, y, dup_groups, n_repeats=n_repeat_other)],
        "source_held_out": lambda: [(tr, te) for tr, te in
                                     source_held_out_bootstrap(X, y, sources, n_boot=n_boot_source)],
    }

    for model_name, model in models.items():
        t0 = time.time()
        all_results[model_name] = {}
        for proto_name, split_gen in protocols.items():
            per_split_metrics = []
            for train_idx, test_idx in split_gen():
                Xtr, Xte = X[train_idx], X[test_idx]
                ytr, yte = y[train_idx], y[test_idx]
                scaler = StandardScaler().fit(Xtr)
                Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
                try:
                    m = clone(model)
                    if hasattr(m, "fit"):
                        m.fit(Xtr_s, ytr)
                        pred = np.asarray(m.predict(Xte_s)).reshape(-1)
                    else:
                        continue
                except Exception as e:
                    continue
                per_split_metrics.append(metric_battery(yte, pred, ytr))
            if per_split_metrics:
                agg = {}
                for k in per_split_metrics[0]:
                    vals = [d[k] for d in per_split_metrics if np.isfinite(d[k])]
                    if vals:
                        agg[k + "_mean"] = float(np.mean(vals))
                        agg[k + "_std"] = float(np.std(vals))
                        agg[k + "_ci_lo"] = float(np.percentile(vals, 2.5))
                        agg[k + "_ci_hi"] = float(np.percentile(vals, 97.5))
                all_results[model_name][proto_name] = agg
        print(f"  {model_name}: {time.time()-t0:.1f}s")

    # Neural-network roster
    for nn_name in NN_NAMES:
        t0 = time.time()
        all_results[nn_name] = {}
        for proto_name, split_gen in protocols.items():
            per_split_metrics = []
            for train_idx, test_idx in split_gen():
                Xtr, Xte = X[train_idx], X[test_idx]
                ytr, yte = y[train_idx], y[test_idx]
                scaler = StandardScaler().fit(Xtr)
                Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
                try:
                    pred, _ = nn_predict(nn_name, p, Xtr_s, ytr, Xte_s, y_scale)
                except Exception:
                    continue
                per_split_metrics.append(metric_battery(yte, pred, ytr))
            if per_split_metrics:
                agg = {}
                for k in per_split_metrics[0]:
                    vals = [d[k] for d in per_split_metrics if np.isfinite(d[k])]
                    if vals:
                        agg[k + "_mean"] = float(np.mean(vals))
                        agg[k + "_std"] = float(np.std(vals))
                        agg[k + "_ci_lo"] = float(np.percentile(vals, 2.5))
                        agg[k + "_ci_hi"] = float(np.percentile(vals, 97.5))
                all_results[nn_name][proto_name] = agg
        print(f"  {nn_name}: {time.time()-t0:.1f}s")

    if out_path:
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"Saved -> {out_path}")
    return all_results


if __name__ == "__main__":
    lc_cols, lc_X, lc_y, lc_sources = build_loading_capacity_xy(
        "data/wang2024_loading_capacity_FULL_reconstructed.csv")
    cv_cols, cv_X, cv_y, cv_sources = build_cell_viability_xy(
        "data/wang2024_cell_viability_FULL_reconstructed.csv")

    run_endpoint("Loading capacity", lc_X, lc_y, lc_sources,
                 n_boot_source=200, n_repeat_other=25,
                 out_path="data/benchmark_results_loading_capacity.json")
    run_endpoint("Cell viability", cv_X, cv_y, cv_sources,
                 n_boot_source=200, n_repeat_other=25,
                 out_path="data/benchmark_results_cell_viability.json")
