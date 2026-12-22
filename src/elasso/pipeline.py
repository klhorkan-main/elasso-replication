"""The E-LASSO pipeline (paper section 2) with each LASSO step replaceable.

Timing, for the forecast of month t+1:
  S step   regress month t's returns on all signals; average the slopes over months 1..t; apply to signals known at t
  C step   regress month t's returns on each signal alone; combine the resulting forecasts of month t+1
  blend    theta from month t's returns and month t's two forecasts, averaged over months 1..t
Nothing dated after month t enters. A signal is used in month t only if no stock misses it in t or t+1, the authors' rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from .estimators import lasso, multivariate, scale_weights, wls_univariate
from .panel import panel, universe

NO_VARIATION = 1e-6  # in a restricted universe a signal can be constant up to rounding; it's then unusable


@dataclass
class Fit:
    coef: np.ndarray            # months x (1 + signals): monthly S-step intercept and slopes, missing where unusable
    ic: np.ndarray              # months x signals: univariate intercepts
    sl: np.ndarray              # months x signals: univariate slopes
    sel_eq14: np.ndarray | None = None   # C-LASSO's selected signals, as the paper's eq. 14 states
    sel_coded: np.ndarray | None = None  # the same, as the authors' code assigns them (see shift_as_coded)
    idx: dict = field(default_factory=dict)  # month -> stock positions; empty means every stock
    y: np.ndarray | None = None  # replacement returns, for simulations


def shift_as_coded(b: np.ndarray) -> np.ndarray:
    """What the authors' R code assigns: it drops the first element twice, so each signal receives the next usable
    signal's coefficient, and R's recycling fills the last slot. This alignment, and not eq. 14, reproduces their output."""
    return np.resize(b[1:], len(b))


def usable(avail: np.ndarray) -> np.ndarray:
    """Signals complete in months t and t+1 (in the last month, complete in t)."""
    use = avail.copy()
    use[:-1] &= avail[1:]
    return use


def _month(t, cols, y, uni, method, groups):
    """S-step regression and univariate slopes for one month. `uni` is a universe rule or this month's stock positions."""
    p = panel()
    idx = uni if isinstance(uni, np.ndarray) else universe(p, t, uni)
    J = len(p.names)
    coef, ic, sl = np.full(J + 1, np.nan), np.full(J, np.nan), np.full(J, np.nan)
    _, me, _ = p.stocks(t, idx)
    y, groups = (y, groups) if idx is None else (y[idx], None if groups is None else groups[idx])
    x = p.block(t, cols, idx)
    if idx is not None:
        live = x.std(axis=0) >= NO_VARIATION
        cols, x = cols[live], x[:, live]
    if len(cols):
        coef[0], coef[1 + cols] = multivariate(x, y, me, method, seed=14000 + t, groups=groups)
        ic[cols], sl[cols] = wls_univariate(x, y, me)
    return coef, ic, sl, idx


def _select(t, cols, y, idx, ic_prev, sl_prev, rule, groups):
    """C-LASSO: non-negative regression of month t's returns on month t's univariate forecasts (eq. 13)."""
    p = panel()
    eq14, coded = np.zeros(len(p.names), bool), np.zeros(len(p.names), bool)
    if len(cols):
        _, me, _ = p.stocks(t, idx)
        y, groups = (y, groups) if idx is None else (y[idx], None if groups is None else groups[idx])
        x = ic_prev[cols] + p.block(t, cols, idx) * sl_prev[cols]
        _, b = lasso(x, y, me, rule, positive=True, seed=24000 + t, groups=groups)
        eq14[cols], coded[cols] = b != 0, shift_as_coded(b) != 0
    return eq14, coded


def fit(method: str = "lasso", uni: str | dict | None = None, y: np.ndarray | None = None, select: bool = True,
        groups: np.ndarray | None = None, n_jobs: int = C.N_JOBS) -> Fit:
    """`method` is the S step; `select` runs C-LASSO, with the same tuning rule; `uni` is a universe rule or {month: positions}."""
    p = panel()
    T, ret = len(p.months), p.ret if y is None else y
    use = usable(p.avail)
    at = lambda a, t: None if a is None else a[p.rows(t)]
    with Parallel(n_jobs=n_jobs, batch_size=8) as pool:
        out = pool(delayed(_month)(t, np.flatnonzero(use[t]), ret[p.rows(t)], uni[t] if isinstance(uni, dict) else uni, method,
                                    at(groups, t)) for t in range(T))
        coef, ic, sl = (np.vstack([o[k] for o in out]) for k in range(3))
        idx = {} if uni is None else {t: o[3] for t, o in enumerate(out)}
        f = Fit(coef, ic, sl, idx=idx, y=y)
        if select:
            rule, both = (method.split(":")[1] if ":" in method else "aicc"), mean_selection(f)
            sel = pool(delayed(_select)(t, np.flatnonzero(both[t]), ret[p.rows(t)], idx.get(t), ic[t - 1], sl[t - 1], rule, at(groups, t))
                       for t in range(1, T))
            none = np.zeros((1, len(p.names)), bool)
            f.sel_eq14, f.sel_coded = (np.vstack([none] + [s[k] for s in sel]) for k in range(2))
    return f


def mean_selection(f: Fit) -> np.ndarray:
    """Every signal with a slope in both t-1 and t. Averaging all of them is C-Mean, the combination without the LASSO."""
    ok = ~np.isnan(f.sl)
    ok[1:] &= ~np.isnan(f.sl[:-1])
    ok[0] = False
    return ok


def average(coef: np.ndarray, window: int | None = None) -> np.ndarray:
    """Mean of each column through each month, skipping missing months; `window` limits how far back it looks."""
    if window == 1:
        return coef
    x = pd.DataFrame(coef)
    if window is not None:
        return x.rolling(window, min_periods=1).mean().to_numpy()
    ok = ~np.isnan(coef)
    n = np.cumsum(ok, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.cumsum(np.nan_to_num(coef), axis=0) / n, np.nan)


def s_forecast(f: Fit, window: int | None = None) -> dict:
    """{month t+1: S-step forecast}, from slopes averaged through t."""
    p, bar, out = panel(), average(f.coef, window), {}
    for t in range(len(p.months) - 1):
        cols = np.flatnonzero(~np.isnan(f.coef[t, 1:]))
        out[t + 1] = bar[t, 0] + p.block(t + 1, cols, f.idx.get(t + 1)) @ bar[t, 1 + cols]
    return out


def c_forecast(f: Fit, sel: np.ndarray) -> dict:
    """{month t+1: average of the selected signals' univariate forecasts}. Zero if none is selected, as the authors code it."""
    p, out = panel(), {}
    for t in range(1, len(p.months) - 1):
        cols, ix = np.flatnonzero(sel[t]), f.idx.get(t + 1)
        z = p.block(t + 1, cols, ix)
        out[t + 1] = (f.ic[t, cols] + z * f.sl[t, cols]).mean(axis=1) if len(cols) else np.zeros(len(z))
    return out


def encompassing_slope(fa, fb, y, me) -> float:
    """Weight on forecast B in the encompassing regression against A (eq. 35-36), before clipping."""
    w, ea, d = me / me.sum(), y - fa, fb - fa
    dd = d - w @ d
    return float((w * dd) @ (ea - w @ ea) / ((w * dd) @ dd))


def blend(f: Fit, s: dict, c: dict, theta: float | None = None, window: int | None = None) -> tuple[dict, pd.DataFrame]:
    """(1 - theta) S + theta C. With `theta` None it's estimated monthly, clipped to [0, 1] and averaged through t."""
    p, ts = panel(), sorted(set(s) & set(c))
    raw = np.full(len(ts), 0.5 if theta is None else theta)
    if theta is None:
        for i, t in enumerate(ts):
            y, me, _ = p.stocks(t, f.idx.get(t))
            if f.y is not None:
                y = f.y[p.rows(t)]
            d = c[t] - s[t]
            if not np.isfinite(d).all():
                raw[i] = np.nan
            elif d.std() > 0:
                raw[i] = np.clip(encompassing_slope(s[t], c[t], y, me), 0, 1)
    bar = average(raw[:, None], window)[:, 0]
    out = {b: (1 - bar[i]) * s[b] + bar[i] * c[b] for i, b in enumerate(ts[1:])}
    return out, pd.DataFrame({"theta": raw, "applied_next_month": bar}, index=[p.months[t] for t in ts])


def e_lasso(f: Fit, selection: str = "coded", window: int | None = None) -> dict:
    """The paper's forecast. selection "coded" is what the authors' package computes; "eq14" is what the paper states."""
    return blend(f, s_forecast(f), c_forecast(f, f.sel_coded if selection == "coded" else f.sel_eq14), window=window)[0]


def no_lasso(f: Fit, theta: float | None = 0.5, window: int | None = None) -> dict:
    """The benchmark: weighted least squares in the S step, a plain average in the C step. `f` must be a WLS (or ridge) fit."""
    return blend(f, s_forecast(f), c_forecast(f, mean_selection(f)), theta=theta, window=window)[0]


