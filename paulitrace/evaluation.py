"""
Surrogate regressors and statistical evaluation utilities matching the paper protocol:
  - Default regularized single-hidden-layer MLP with 5-fold inner CV over alpha
  - Cross-regressor sensitivity suite (RidgeCV, RF, SVR, GBDT)
  - Nadeau-Bengio corrected resampled t-test (p_NB)
  - Paired circuit bootstrap 95% confidence intervals (2,000 draws)
  - Holm-Bonferroni multiple-comparison adjustment and partial Spearman correlation
"""

import math

import numpy as np
from scipy.stats import rankdata, spearmanr, t as student_t
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def make_regressor(name: str = "MLP_CV", n_jobs: int = 1):
    """Instantiate one of the five standardized surrogate regressors."""
    if name == "MLP_CV":
        return make_pipeline(
            StandardScaler(),
            GridSearchCV(
                MLPRegressor(
                    hidden_layer_sizes=(16,),
                    activation="relu",
                    solver="lbfgs",
                    max_iter=600,
                    random_state=42,
                ),
                param_grid={"alpha": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]},
                cv=5,
                scoring="neg_mean_squared_error",
                n_jobs=n_jobs,
            ),
        )
    if name == "RidgeCV":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25), cv=5))
    if name == "RF":
        return RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=n_jobs)
    if name == "SVR":
        return make_pipeline(StandardScaler(), SVR(kernel="rbf", C=3.0, epsilon=0.05))
    if name == "GBDT":
        return GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.06, random_state=42)
    raise ValueError(f"Unknown regressor name: {name}")


def nadeau_bengio_test(a, b, n_train: int, n_test: int):
    """
    Nadeau-Bengio (2003) corrected resampled paired t-test accounting for
    overlap across repeated random train/test splits of a shared pool.
    """
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n_reps = len(diff)
    mean_d = float(np.mean(diff))
    var_d = float(np.var(diff, ddof=1))
    if var_d <= 1e-18:
        return {
            "mean_diff": round(mean_d, 4),
            "sd_diff": 0.0,
            "se_nb": 0.0,
            "t_nb": 0.0,
            "p_nb": 1.0,
            "ci95_nb": [round(mean_d, 4), round(mean_d, 4)],
        }
    se_nb = math.sqrt((1.0 / n_reps + float(n_test) / float(n_train)) * var_d)
    t_stat = mean_d / se_nb
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=n_reps - 1))
    t_crit = float(student_t.ppf(0.975, df=n_reps - 1))
    return {
        "mean_diff": round(mean_d, 4),
        "sd_diff": round(math.sqrt(var_d), 4),
        "se_nb": round(se_nb, 4),
        "t_nb": round(t_stat, 3),
        "p_nb": float(f"{p_val:.4g}"),
        "ci95_nb": [round(mean_d - t_crit * se_nb, 4), round(mean_d + t_crit * se_nb, 4)],
    }


def paired_bootstrap_ci(y_true, pred_a, pred_b=None, n_boot: int = 2000, seed: int = 42):
    """2,000-draw circuit-level bootstrap 95% CI for Spearman rho (or paired delta rho)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ra = float(spearmanr(pred_a[idx], y_true[idx]).statistic)
        if not np.isfinite(ra):
            continue
        if pred_b is None:
            vals.append(ra)
        else:
            rb = float(spearmanr(pred_b[idx], y_true[idx]).statistic)
            if np.isfinite(rb):
                vals.append(ra - rb)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def holm_adjust(p_dict: dict):
    """Holm-Bonferroni step-down familywise error-rate adjustment."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adj[k] = running
    return adj


def partial_spearman_boot(x, y, Z, n_boot: int = 2000, seed: int = 42):
    """Partial Spearman rank correlation between x and y controlling for columns of Z."""
    def _calc(xv, yv, zv):
        rx, ry = rankdata(xv), rankdata(yv)
        rz = np.column_stack([rankdata(zv[:, j]) for j in range(zv.shape[1])] + [np.ones(len(xv))])
        bx, _, _, _ = np.linalg.lstsq(rz, rx, rcond=None)
        by, _, _, _ = np.linalg.lstsq(rz, ry, rcond=None)
        r, p = spearmanr(rx - rz @ bx, ry - rz @ by)
        return float(r), float(p)

    r0, p0 = _calc(x, y, Z)
    rng = np.random.default_rng(seed)
    n = len(x)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rb, _ = _calc(x[idx], y[idx], Z[idx])
        if np.isfinite(rb):
            boots.append(rb)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"rho_partial": round(r0, 4), "p_value": float(p0), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def compute_reliability_3starts(mat3: np.ndarray):
    """Compute multi-start optimization reliability (ICC(1,1), ICC(1,3), rank agreement)."""
    n_s, k_s = mat3.shape
    sigma_med = float(np.median(np.std(mat3, axis=1, ddof=1)))
    grand = float(mat3.mean())
    msb = k_s * float(np.sum((mat3.mean(axis=1) - grand) ** 2)) / (n_s - 1)
    msw = float(np.sum((mat3 - mat3.mean(axis=1, keepdims=True)) ** 2)) / (n_s * (k_s - 1))
    icc_11 = float((msb - msw) / max(msb + (k_s - 1) * msw, 1e-12))
    icc_1k = float((msb - msw) / max(msb, 1e-12))
    return {
        "n_circuits": int(n_s),
        "n_starts": int(k_s),
        "sigma_med_1start": round(sigma_med, 4),
        "icc_1_1": round(icc_11, 4),
        "icc_1_3": round(icc_1k, 4),
        "rho_1_vs_3mean": round(float(spearmanr(mat3[:, 0], mat3.mean(axis=1)).statistic), 4),
        "rho_1_vs_3best": round(float(spearmanr(mat3[:, 0], mat3.max(axis=1)).statistic), 4),
        "rho_2best_vs_3best": round(float(spearmanr(mat3[:, :2].max(axis=1), mat3.max(axis=1)).statistic), 4),
    }
