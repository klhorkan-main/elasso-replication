"""Is the difference between two strategies zero, and is it small enough to call them equivalent?"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import sharpe

MARGIN = 0.10
Z95, Z80 = 1.6448536269514722, 0.8416212335729143


def nw_cov(u: np.ndarray, lag: int) -> np.ndarray:
    """Newey-West long-run covariance of the rows of u."""
    u = u - u.mean(axis=0)
    s = u.T @ u / len(u)
    for k in range(1, lag + 1):
        g = u[k:].T @ u[:-k] / len(u)
        s += (1 - k / (lag + 1)) * (g + g.T)
    return s


def sharpe_diff(a, b, lag: int = 12) -> tuple[float, float]:
    """Annualized Sharpe(a) - Sharpe(b) and its Ledoit-Wolf (2008) HAC delta-method standard error."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ma, mb, ga, gb = a.mean(), b.mean(), (a**2).mean(), (b**2).mean()
    sa, sb = np.sqrt(ga - ma**2), np.sqrt(gb - mb**2)
    grad = np.array([ga / sa**3, -gb / sb**3, -0.5 * ma / sa**3, 0.5 * mb / sb**3])
    var = grad @ nw_cov(np.column_stack([a, b, a**2, b**2]), lag) @ grad / len(a)
    return float(np.sqrt(12) * (ma / sa - mb / sb)), float(np.sqrt(12 * var))


def sharpe_diff_iid(a, b) -> tuple[float, float]:
    """The same difference with the Jobson-Korkie-Memmel standard error, which assumes iid returns."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    sa, sb, rho = a.mean() / a.std(ddof=1), b.mean() / b.std(ddof=1), np.corrcoef(a, b)[0, 1]
    var = (2 * (1 - rho) + 0.5 * (sa**2 + sb**2 - 2 * sa * sb * rho**2)) / len(a)
    return float(np.sqrt(12) * (sa - sb)), float(np.sqrt(12 * var))


def bootstrap_interval(a, b, block: int = 12, draws: int = 10_000, seed: int = 0) -> list[float]:
    """90% interval for the Sharpe difference from a paired circular block bootstrap."""
    a, b, n = np.asarray(a, float), np.asarray(b, float), len(a)
    first = np.random.default_rng(seed).integers(0, n, size=(draws, int(np.ceil(n / block))))
    pick = ((first[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    sr = lambda x: x[pick].mean(1) / x[pick].std(1, ddof=1)
    return [float(q) for q in np.quantile(np.sqrt(12) * (sr(a) - sr(b)), [0.05, 0.95])]


def mean_diff(d, lag: int = 12) -> tuple[float, float]:
    d = np.asarray(d, float)
    return float(d.mean()), float(np.sqrt(nw_cov(d[:, None], lag)[0, 0] / len(d)))


def tost(est: float, se: float, margin: float = MARGIN) -> dict:
    """Two one-sided 5% tests: equivalent if the 90% interval lies inside +-margin. `mde` is detectable with 80% power."""
    lo, hi = est - Z95 * se, est + Z95 * se
    return {"est": est, "se": se, "t": est / se if se > 0 else np.nan, "ci90": [lo, hi],
            "equivalent": bool(lo > -margin and hi < margin), "mde": (Z95 + Z80) * se}


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """a minus b, on shared months, for frames from evaluate.evaluate()."""
    j = a.index.intersection(b.index)
    a, b = a.loc[j], b.loc[j]
    boot = bootstrap_interval(a["ls"], b["ls"])
    out = {"months": len(j), "sharpe": [sharpe(a["ls"]), sharpe(b["ls"])], "d_sharpe": tost(*sharpe_diff(a["ls"], b["ls"])),
           "d_sharpe_iid": tost(*sharpe_diff_iid(a["ls"], b["ls"])), "d_sharpe_bootstrap_ci90": boot,
           "return_corr": float(np.corrcoef(a["ls"], b["ls"])[0, 1])}
    if "r2csos" in a:
        out |= {"r2csos": [float(a["r2csos"].mean()), float(b["r2csos"].mean())], "d_r2csos": tost(*mean_diff(a["r2csos"] - b["r2csos"]))}
    return out
