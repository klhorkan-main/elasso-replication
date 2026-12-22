"""Characteristic payoffs implied by the E-LASSO forecast (eq. 18) and their Fama-MacBeth averages (Table AIV)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluate import hac_se
from .panel import panel
from .pipeline import Fit, average


def monthly_payoffs(f: Fit, sel: np.ndarray, theta: pd.DataFrame) -> pd.DataFrame:
    """The weight on each signal in the forecast made at month t: (1 - theta) b_bar + theta 1(selected) d / |selected|."""
    p, bar, out = panel(), average(f.coef), {}
    for d, th in theta["applied_next_month"].items():
        t = p.months.index(d)
        if t == len(p.months) - 1:
            continue
        c = th * sel[t] * np.nan_to_num(f.sl[t]) / max(sel[t].sum(), 1)
        out[d] = np.where(np.isnan(f.coef[t, 1:]), np.nan, (1 - th) * np.nan_to_num(bar[t, 1:]) + c)
    return pd.DataFrame(out, index=p.names).T


def table_sample(payoffs: pd.DataFrame, f: Fit) -> pd.DataFrame:
    """Drop each signal's first usable month. The paper doesn't say so; it's inferred, because all 207 printed averages
    then match, against 193 without it."""
    p = panel()
    ok = pd.DataFrame(~np.isnan(f.coef[:, 1:]), index=p.months, columns=p.names)
    return payoffs.where((ok & ok.shift(1, fill_value=False)).loc[payoffs.index])


def fama_macbeth(payoffs: pd.DataFrame, start: str, end: str, lag: int = 120, prewhite: bool = True) -> pd.DataFrame:
    """Average payoff and t-statistic by signal. Lag 120 with prewhitening is inferred from the counts in footnote 26."""
    rows = {}
    for name, x in payoffs.loc[start:end].items():
        v = x.dropna().to_numpy(float)
        rows[name] = {"payoff": v.mean(), "t": v.mean() / hac_se(v, lag, prewhite), "months": len(v)}
    return pd.DataFrame(rows).T
