"""Forecast accuracy (paper section 3) and the value-weighted long-short portfolio (section 4.4). Returns in percent."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .panel import NYSE, panel

QUINTILES, DECILES = (0.2, 0.8), (0.1, 0.9)


def month_stats(f: np.ndarray, y: np.ndarray, me: np.ndarray) -> dict:
    """One month's value-weighted statistics (eq. 19-32). Forecast and return are both demeaned across stocks."""
    w = me / me.mean()
    fd, yd = f - np.mean(w * f), y - np.mean(w * y)
    msfe, bench = np.mean(w * (yd - fd) ** 2), np.mean(w * yd**2)
    sxx, sxy, syy = np.sum(w * fd**2), np.sum(w * fd * yd), np.sum(w * yd**2)
    return {"vol": np.sqrt(np.mean(w * fd**2)), "r2csos": 100 * (1 - msfe / bench),
            "delta": sxy / sxx if sxx > 0 else np.nan, "r2csmz": 100 * sxy**2 / (sxx * syy) if sxx > 0 else np.nan}


def legs(f: np.ndarray, exch: np.ndarray, breaks=QUINTILES) -> tuple[np.ndarray, np.ndarray]:
    """Masks for the bottom and top groups. Breakpoints come from NYSE stocks; every stock is sorted."""
    nyse = exch == NYSE
    low, high = np.quantile(f[nyse] if nyse.sum() >= 5 else f, breaks)  # tiny universes can lack NYSE stocks
    return f <= low, f >= high


def month_returns(f, y, me, exch, breaks=QUINTILES) -> dict:
    """`me` is the market value at the start of the month the return covers."""
    short, long_ = legs(f, exch, breaks)
    r_s, r_l = me[short] @ y[short] / me[short].sum(), me[long_] @ y[long_] / me[long_].sum()
    return {"long": r_l, "short": r_s, "ls": r_l - r_s}


def evaluate(fc: dict, idx: dict | None = None, y: np.ndarray | None = None, start=C.START, end=C.END, breaks=QUINTILES) -> pd.DataFrame:
    """Monthly accuracy and long-short returns from {month index: forecast}. `y` replaces the panel's returns.

    Months whose forecast is missing or constant are skipped: the model has no usable signal yet.
    """
    p, rows = panel(), {}
    for t in sorted(fc):
        f, d = fc[t], p.months[t]
        if not pd.Timestamp(start) <= d <= pd.Timestamp(end) or not np.isfinite(f).any() or f.std() == 0:
            continue
        if not np.isfinite(f).all():
            raise ValueError(f"{d:%Y-%m}: {(~np.isfinite(f)).sum()} of {len(f)} forecasts are missing")
        ix = None if idx is None else idx.get(t)
        ret, me, ex = p.stocks(t, ix)
        if y is not None:
            ret = y[p.rows(t)] if ix is None else y[p.rows(t)][ix]
        rows[d] = {**month_stats(f, ret, me), **month_returns(f, ret, me, ex, breaks)}
    return pd.DataFrame(rows).T.sort_index().astype(float)


def hac_se(y: np.ndarray, lag: int = 0, prewhite: bool = True) -> float:
    """Newey-West standard error of a mean, optionally with AR(1) prewhitening.

    The authors call R's sandwich::NeweyWest(fit, lag = 0), which prewhitens by default and divides by the original
    sample size. The defaults here follow that, and reproduce the printed t-statistics.
    """
    u = np.asarray(y, float) - np.mean(y)
    n, rho = len(u), 0.0
    if prewhite:
        rho = float(u[:-1] @ u[1:] / (u[:-1] @ u[:-1]))
        u = u[1:] - rho * u[:-1]
    meat = u @ u + sum(2 * (1 - i / (lag + 1)) * (u[:-i] @ u[i:]) for i in range(1, lag + 1))
    return float(np.sqrt(meat / n / (1 - rho) ** 2 / n))


def accuracy_row(m: pd.DataFrame) -> dict:
    """Time-series averages with t-statistics, as in Tables 1 and AIII."""
    r2, d, se_d = m["r2csos"].mean(), m["delta"].mean(), hac_se(m["delta"])
    return {"vol": m["vol"].mean(), "r2csos": r2, "t_r2csos": r2 / hac_se(m["r2csos"]), "delta": d,
            "t_delta0": d / se_d, "t_delta1": (d - 1) / se_d, "r2csmz": m["r2csmz"].mean()}


def sharpe(x) -> float:
    x = np.asarray(x, float)
    return float(np.sqrt(12) * x.mean() / x.std(ddof=1))


def performance(r) -> dict:
    """Annualized mean, volatility and Sharpe, with the compounded drawdown (the definition that gives the paper's number)."""
    r = np.asarray(r, float)
    path = np.r_[1.0, np.cumprod(1 + r / 100)]
    mean, vol, mdd = 12 * r.mean(), np.sqrt(12) * r.std(ddof=1), 100 * (1 - path / np.maximum.accumulate(path)).max()
    return {"mean": mean, "vol": vol, "sharpe": mean / vol, "mdd": mdd, "calmar": mean / mdd}


# Assumed one-side trading cost, percent of dollars traded, by NYSE size group (below the 20th, 50th, 80th percentile, above)
COST_BY_SIZE = np.array([1.00, 0.40, 0.15, 0.05])


def size_groups(me: np.ndarray, exch: np.ndarray) -> np.ndarray:
    """0 micro, 1 small, 2 large, 3 mega: NYSE 20th, 50th and 80th percentiles."""
    return np.searchsorted(np.quantile(me[exch == NYSE], (0.2, 0.5, 0.8)), me, side="right")


def trading(fc: dict, start=C.START, end=C.END) -> pd.DataFrame:
    """Gross return, turnover (sum of both legs' one-way turnover) and size-tiered cost, month by month."""
    p, held, last_rate, rows = panel(), {}, pd.Series(dtype=float), {}
    for t in sorted(fc):
        if not pd.Timestamp(start) <= p.months[t] <= pd.Timestamp(end):
            continue
        y, me, ex = p.stocks(t)
        ids = p.permno[p.rows(t)]
        rate = pd.Series(COST_BY_SIZE[size_groups(me, ex)], index=ids)
        rate = rate.reindex(rate.index.union(last_rate.index)).fillna(last_rate)  # a stock that left is sold at its last rate
        out = {"turnover": 0.0, "cost": 0.0}
        for name, mask in zip(("short", "long"), legs(fc[t], ex)):
            w = pd.Series(me[mask] / me[mask].sum(), index=ids[mask])
            out[name] = float(w @ y[mask])
            if name in held:
                trade = w.sub(held[name], fill_value=0.0).abs()
                out["turnover"] += 0.5 * trade.sum()
                out["cost"] += float((trade * rate.reindex(trade.index)).sum())
            else:
                out["turnover"] = np.nan
            grown = w * (1 + y[mask] / 100)
            held[name] = grown / grown.sum()
        last_rate = rate
        rows[p.months[t]] = {**out, "ls": out["long"] - out["short"]}
    return pd.DataFrame(rows).T.sort_index()
