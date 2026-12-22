"""One month's cross-sectional estimators. Weights are market values, rescaled to mean 1.

Nothing here sees more than one month, so every choice of penalty uses that month's cross-section only.
"""
from __future__ import annotations

import numpy as np

from .glmnet_path import glmnet_path

LM_TOL = 1e-7  # R's lm() treats a column this close to the intercept as aliased


def scale_weights(w: np.ndarray) -> np.ndarray:
    w = np.asarray(w, dtype=float)
    return w / w.mean()


def aicc(resid: np.ndarray, w: np.ndarray, df: float, n: float | None = None) -> float:
    """Corrected AIC as coded by the authors: the denominator is n - df, not the textbook n - df - 1."""
    n = len(resid) if n is None else n
    if df >= n:
        return np.inf
    return n * np.log(np.mean(w * resid**2)) + 2 * df * n / (n - df)


def effective_df(b: np.ndarray) -> int:
    """The authors' rule: 0 only when the coefficients sum to exactly 0, otherwise the nonzero count."""
    return 0 if b.sum() == 0 else int(np.count_nonzero(b))


def effective_n(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w**2).sum())


def _folds(rule: str, n: int, seed: int, groups) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if rule == "cv5_group":
        g = np.unique(groups, return_inverse=True)[1]
        return rng.permutation(g.max() + 1)[g] % 5
    return rng.permutation(n) % 5


def lasso(x, y, w, rule: str = "aicc", positive: bool = False, seed: int = 0, groups=None) -> tuple[float, np.ndarray]:
    """Weighted LASSO with the penalty chosen by `rule`. Returns the intercept and slopes.

    aicc       the paper's rule
    aicc_neff  AICc with n replaced by the effective number of stocks under value weights
    cv5        5-fold cross-validation, value-weighted error on the held-out fold
    cv5_ew     the same, with equal-weighted error
    cv5_group  the same as cv5, with whole groups (for example industries) assigned to folds
    """
    w = scale_weights(w)
    ic, co, lams, _ = glmnet_path(x, y, w, positive=positive)
    if rule in ("aicc", "aicc_neff"):
        n = len(y) if rule == "aicc" else effective_n(w)
        fitted = ic + x @ co
        k = int(np.argmin([aicc(y - fitted[:, j], w, effective_df(co[:, j]), n) for j in range(co.shape[1])]))
        return float(ic[k]), co[:, k]
    if rule not in ("cv5", "cv5_ew", "cv5_group"):
        raise ValueError(rule)
    fold = _folds(rule, len(y), seed, groups)
    err = np.zeros(len(lams))
    for f in range(5):
        train, test = fold != f, fold == f
        if test.sum() == 0 or train.sum() < 10:
            continue
        ic_f, co_f, lams_f, _ = glmnet_path(x[train], y[train], scale_weights(w[train]), positive=positive)
        near = np.abs(np.log(lams_f)[None, :] - np.log(lams)[:, None]).argmin(axis=1)  # nearest penalty on this fold's path
        pred = ic_f[near] + x[test] @ co_f[:, near]
        fold_w = 1.0 if rule == "cv5_ew" else w[test][:, None]
        err += (fold_w * (y[test][:, None] - pred) ** 2).sum(axis=0)
    k = int(np.argmin(err))
    return float(ic[k]), co[:, k]


def wls(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray]:
    """Weighted least squares with an intercept. Minimum-norm, so collinear signals don't fail."""
    x = x[:, None] if x.ndim == 1 else x
    root = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(y)), x]) * root[:, None], y * root, rcond=None)
    return float(beta[0]), beta[1:]


def ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, np.ndarray]:
    """Weighted ridge tuned by the same AICc, with trace(H) as the degrees of freedom. It shrinks but drops nothing."""
    w, n = scale_weights(w), len(y)
    xm, ym, root = (w[:, None] * x).mean(axis=0), float((w * y).mean()), np.sqrt(w)
    X, Y = (x - xm) * root[:, None], (y - ym) * root
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    uy, lam0 = u.T @ Y, float(np.abs(X.T @ Y).max() / n)
    best, coef = np.inf, None
    for lam in lam0 * np.logspace(2, -3, 100):
        d = s**2 + n * lam
        b = vt.T @ (s * uy / d)
        score = aicc((Y - X @ b) / root, w, float((s**2 / d).sum()))
        if score < best:
            best, coef = score, b
    return float(ym - xm @ coef), coef


def wls_univariate(z: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Intercept and slope of y on each column of z separately (paper eq. 9). Aliased columns get a missing slope."""
    w = scale_weights(w)
    wz = w[:, None] * z
    zm, ym = wz.sum(axis=0) / w.sum(), float(w @ y / w.sum())
    zc = z - zm
    sxx, sxy = (w[:, None] * zc**2).sum(axis=0), zc.T @ (w * (y - ym))
    aliased = np.sqrt(sxx) < LM_TOL * np.sqrt((wz * z).sum(axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = np.where(aliased, np.nan, sxy / sxx)
    return np.where(aliased, np.nan, ym - slope * zm), slope


def multivariate(x, y, w, method: str, seed: int = 0, groups=None) -> tuple[float, np.ndarray]:
    """The S step for one month: "wls", "ridge", "lasso" (AICc), or "lasso:<rule>"."""
    if method == "wls":
        return wls(x, y, scale_weights(w))
    if method == "ridge":
        return ridge(x, y, w)
    return lasso(x, y, w, method.split(":")[1] if ":" in method else "aicc", seed=seed, groups=groups)
