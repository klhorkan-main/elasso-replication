"""Factor data and spanning regressions (paper Table 3 market row, Table 4). All returns are in percent per month."""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import FACTORS

MODELS = {"Carhart": ["MKT", "SMB", "HML", "MOM"], "FF5": ["MKT", "SMB", "HML", "RMW", "CMA"], "q5": ["MKT", "ME", "IA", "ROE", "EG"], "Stambaugh-Yuan": ["MKT", "SMB", "MGMT", "PERF"]}


def _dates(values) -> pd.DatetimeIndex:
    return pd.to_datetime(pd.Series(values).astype(int).astype(str), format="%Y%m").values


def read_french(zip_name: str, columns: list[str]) -> pd.DataFrame:
    """Monthly block of a French data library file. Annual rows have four-digit dates, so a six-digit match skips them."""
    with zipfile.ZipFile(FACTORS / zip_name) as z:
        text = z.read(z.namelist()[0]).decode("latin1")
    rows = [line.strip() for line in text.splitlines() if re.match(r"\s*\d{6},", line)]
    df = pd.read_csv(io.StringIO("\n".join(rows)), header=None, names=["date"] + columns, na_values=["-99.99", "-999", "-99.990"])
    df["date"] = _dates(df["date"])
    return df.set_index("date").astype(float)


def read_q5() -> pd.DataFrame:
    df = pd.read_csv(FACTORS / "q5_factors_monthly_2025.csv")
    df.index = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    return df.rename(columns={"R_MKT": "MKT", "R_ME": "ME", "R_IA": "IA", "R_ROE": "ROE", "R_EG": "EG", "R_F": "RF"})[["MKT", "ME", "IA", "ROE", "EG", "RF"]].astype(float)


def read_stambaugh_yuan() -> pd.DataFrame:
    """Published in decimals, so converted to percent."""
    df = pd.read_csv(FACTORS / "M4.csv")
    df.index = _dates(df["YYYYMM"])
    return (100 * df.rename(columns={"MKTRF": "MKT"})[["MKT", "SMB", "MGMT", "PERF", "RF"]]).astype(float)


def load_models() -> dict[str, pd.DataFrame]:
    ff3 = read_french("F-F_Research_Data_Factors_CSV.zip", ["MKT", "SMB", "HML", "RF"])
    mom = read_french("F-F_Momentum_Factor_CSV.zip", ["MOM"])
    ff5 = read_french("F-F_Research_Data_5_Factors_2x3_CSV.zip", ["MKT", "SMB", "HML", "RMW", "CMA", "RF"])
    return {"Carhart": ff3[["MKT", "SMB", "HML"]].join(mom), "FF5": ff5[MODELS["FF5"]], "q5": read_q5()[MODELS["q5"]], "Stambaugh-Yuan": read_stambaugh_yuan()[MODELS["Stambaugh-Yuan"]], "_market": ff3[["MKT"]]}


def hac_cov(x: np.ndarray, resid: np.ndarray, lag: int = 0, prewhite: bool = True) -> np.ndarray:
    """OLS coefficient covariance, following R's sandwich::NeweyWest(fit, lag=, prewhite=). `x` includes the constant."""
    n = len(resid)
    u = x * resid[:, None]
    k = u.shape[1]
    d = np.eye(k)
    if prewhite:
        a = np.linalg.lstsq(u[:-1], u[1:], rcond=None)[0].T  # VAR(1) with no constant
        d = np.linalg.inv(np.eye(k) - a)
        u = u[1:] - u[:-1] @ a.T
    m = len(u)
    meat = u.T @ u
    for i in range(1, lag + 1):
        g = u[:-i].T @ u[i:]
        meat = meat + (1 - i / (lag + 1)) * (g + g.T)
    meat = d @ meat @ d.T / n
    bread = np.linalg.inv(x.T @ x / n)
    return bread @ meat @ bread / n


@dataclass
class SpanFit:
    names: list[str]
    coef: np.ndarray
    t: np.ndarray
    r2: float
    n: int

    @property
    def alpha_annual(self) -> float:
        return 12 * float(self.coef[0])

    def loading(self, name: str) -> float:
        return float(self.coef[1 + self.names.index(name)])

    def t_of(self, name: str) -> float:
        return float(self.t[1 + self.names.index(name)])


def spanning(returns: pd.Series, factors: pd.DataFrame, se_type: str = "classical", lag: int = 0, prewhite: bool = True) -> SpanFit:
    """Regress a zero-investment return on the factors, over the months both cover.

    se_type "classical" fits Table 4's printed stars best (21 of 22). "hac" uses hac_cov.
    """
    j = pd.concat([returns.astype(float).rename("y"), factors], axis=1, join="inner").dropna()
    y = j["y"].to_numpy(float)
    x = np.column_stack([np.ones(len(y)), j[factors.columns].to_numpy(float)])
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    e = y - x @ b
    cov = (e @ e / (len(y) - x.shape[1])) * np.linalg.inv(x.T @ x) if se_type == "classical" else hac_cov(x, e, lag, prewhite)
    se = np.sqrt(np.diag(cov))
    return SpanFit(list(factors.columns), b, b / se, float(1 - e @ e / ((y - y.mean()) @ (y - y.mean()))), len(y))
