"""Positive control: simulated panels in which only k signals carry a premium, so a selector has something to find.

Real returns keep their characteristics, sizes and residuals. Only the priced part is replaced: each month's estimated
slopes are swapped for those of a randomly drawn month, less their full-sample mean, plus the planted premia. A signal that
the drawn month lacks gets only its planted premium.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .panel import panel
from .pipeline import Fit, average

TARGET_SD = 0.56  # percent a month: E-LASSO's forecast dispersion (0.43) times its bias slope (1.31)


def planted_premia(k: int, seed: int) -> np.ndarray:
    """k nonzero premia among signals available every month, scaled so the true forecast's value-weighted sd is TARGET_SD."""
    p = panel()
    rng = np.random.default_rng([20261107, k, seed])
    pick = rng.choice(np.flatnonzero(p.avail.all(axis=0)), k, replace=False)
    b = np.zeros(len(p.names))
    b[pick] = rng.standard_normal(k)
    sds = []
    for t in range(0, len(p.months), 12):
        w = p.me[p.rows(t)] / p.me[p.rows(t)].sum()
        f = p.block(t, pick) @ b[pick]
        sds.append(np.sqrt(w @ (f - w @ f) ** 2))
    return b * TARGET_SD / float(np.mean(sds))


def planted_returns(beta: np.ndarray, wls_fit: Fit, seed: int) -> np.ndarray:
    p = panel()
    slopes = wls_fit.coef[:, 1:]
    coef, noise = np.nan_to_num(slopes), np.nan_to_num(slopes - np.nanmean(slopes, axis=0))  # zero where a slope is missing
    donor = np.random.default_rng([20261108, seed]).permutation(len(p.months))
    y = np.empty_like(p.ret)
    for t in range(len(p.months)):
        cols, r = np.flatnonzero(p.avail[t]), p.rows(t)
        y[r] = p.ret[r] + p.block(t, cols) @ (noise[donor[t], cols] - coef[t, cols] + beta[cols])
    return y


def selector_forecast(f: Fit, cutoff: float = 3.0) -> dict:
    """Select after averaging: keep signals whose average slope through month t has |t| of at least `cutoff`."""
    p, x = panel(), f.coef[:, 1:]
    n = np.cumsum(~np.isnan(x), axis=0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.cumsum(np.nan_to_num(x), axis=0) / n
        var = np.cumsum(np.nan_to_num(x) ** 2, axis=0) / n - m**2
        keep = np.nan_to_num(np.abs(m / np.sqrt(var / np.maximum(n - 1, 1))), posinf=0.0) >= cutoff
    keep &= ~np.isnan(x) & (n >= 2)
    bar, out = average(f.coef), {}
    for t in range(len(p.months) - 1):
        cols = np.flatnonzero(keep[t] & p.avail[t + 1])
        out[t + 1] = bar[t, 0] + p.block(t + 1, cols) @ bar[t, 1 + cols]
    return out


def corr_with_truth(fc: dict, beta: np.ndarray, start: str) -> float:
    """Average monthly value-weighted correlation between a forecast and the planted expected return."""
    p, cols, out = panel(), np.flatnonzero(beta), []
    for t, f in fc.items():
        if p.months[t] < pd.Timestamp(start) or f.std() == 0:
            continue
        w = p.me[p.rows(t)] / p.me[p.rows(t)].sum()
        truth = p.block(t, cols) @ beta[cols]
        a, b = f - w @ f, truth - w @ truth
        out.append(w @ (a * b) / np.sqrt((w @ a**2) * (w @ b**2)))
    return float(np.mean(out))
