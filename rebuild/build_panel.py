"""Rebuild the stock-month panel from CRSP and Chen and Zimmermann's open-source signals, through 2025.

  python rebuild/build_panel.py YYYYMM OUT_DIR      last return month, and where to write the arrays

Needs, under $ELASSO_DATA:
  crsp/{msf,msenames,msf_v2}.parquet    from rebuild/pull_wrds.py
  osap/Predictors.parquet               Chen-Zimmermann's stock-level signals, one column each, with permno and yyyymm
  osap/SignalDoc.csv                    their documentation file
Signal names come from the authors' panel ($ELASSO_PANEL), so scripts/prepare_panel.py runs first.

A row for month t holds month t's return and signals known at the end of month t-1. The construction was inferred by
comparing with the authors' file on 2015-2021. Known differences from it:
  - a stock without a return in month t is left out of month t. That includes stocks that delist during it, so delisting
    returns are missing from every portfolio, as in their file;
  - their common-equity screen isn't applied. Each timing we tried dropped about 3% of the stocks in their file. Requiring a
    return in the prior month keeps nearly all of them and removes most of the extra ones;
  - IdioRisk isn't in the 2026.10 signal release, so it's missing throughout;
  - the authors' file matches the 2022.03 release, and some signals changed after it. BM is defined differently, for example,
    and REV6 covers many more stocks. On the 2022.03 release, with its own names, every signal that build_month makes has a
    median rank correlation of 1.000 with theirs over the eight months we tried (1975 to 2020). The one poor match is
    ChangeInRecommendation in June 2020, at 0.62.
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from joblib import Parallel, delayed

from elasso import config as C
from elasso.panel import panel, write_panel

CRSP, OSAP = C.DATA / "crsp", C.DATA / "osap"
# The authors' names (from the 2022.03 release) on the left, the 2026.10 release's on the right. The 2022.03 documentation
# defines zerotrade as the 6-month average and zerotradeAlt1 as the 1-month one. An earlier version had these two swapped.
ALIAS = {"zerotrade": "zerotrade6M", "zerotradeAlt1": "zerotrade1M", "zerotradeAlt12": "zerotrade12M"}
CHECK_MONTHS = pd.to_datetime([f"{y}-06-01" for y in range(1965, 2021, 5)])
NOT_IN_RELEASE = ("IdioRisk",)
FROM_CRSP = ("LogPrice", "LogSize", "ShortTermReversal")
LAST_LEGACY = 202412  # the legacy CRSP monthly file ends here; later months use the v2 file


def lagged(x: pd.DataFrame) -> pd.DataFrame:
    """Last month's market value, price and return, only when the previous row really is the previous month."""
    x = x.sort_values(["permno", "ym"], ignore_index=True)
    month = x["ym"] // 100 * 12 + x["ym"] % 100
    ok = (x["permno"] == x["permno"].shift(1)) & (month - month.shift(1) == 1)
    for c in ("me", "prc", "ret"):
        x[f"{c}_lag"] = x[c].shift(1).where(ok)
    return x


def legacy() -> pd.DataFrame:
    x, names = pd.read_parquet(CRSP / "msf.parquet"), pd.read_parquet(CRSP / "msenames.parquet")
    x["date"], names["namedt"], names["nameendt"] = pd.to_datetime(x["date"]), pd.to_datetime(names["namedt"]), pd.to_datetime(names["nameendt"])
    x = x.merge(names[["permno", "namedt", "nameendt", "shrcd", "exchcd"]], on="permno")
    x = x[x["date"].between(x["namedt"], x["nameendt"])]
    x["ym"], x["me"] = x["date"].dt.year * 100 + x["date"].dt.month, x["prc"].abs() * x["shrout"]
    x["common"] = x["shrcd"].isin([10, 11])
    return lagged(x[["permno", "ym", "ret", "prc", "me", "common", "exchcd"]])


def v2() -> pd.DataFrame:
    """The v2 file in the legacy layout. v2 reports a return in a stock's first and delisting months and legacy doesn't;
    blanking them raised universe agreement on 2022-2024 from 99.0% to 99.95%."""
    v = pd.read_parquet(CRSP / "msf_v2.parquet")
    common = (v["sharetype"] == "NS") & (v["securitytype"] == "EQTY") & (v["securitysubtype"] == "COM") & (v["usincflg"] == "Y") & v["issuertype"].isin(["ACOR", "CORP"])
    first = v.groupby("permno")["yyyymm"].transform("min")
    ret = v["mthret"].astype(float).mask((v["yyyymm"] == first) | (v["mthdelflg"] != "N"))
    return lagged(pd.DataFrame({"permno": v["permno"].astype("int64"), "ym": v["yyyymm"].astype(int), "ret": ret, "prc": v["mthprc"].astype(float).abs(), "me": v["mthcap"].astype(float),
                                "common": common, "exchcd": v["primaryexch"].map({"N": 1, "A": 2, "Q": 3}).fillna(0).astype(int)}))


@lru_cache(maxsize=1)
def crsp() -> dict[int, pd.DataFrame]:
    """Month -> eligible stocks: common shares on NYSE, AMEX or Nasdaq, with a return this month and last."""
    a, b = legacy(), v2()
    x = pd.concat([a[a["ym"] <= LAST_LEGACY], b[b["ym"] > LAST_LEGACY]])
    x = x[x["common"] & x["exchcd"].isin([1, 2, 3]) & x["ret"].notna() & x["ret_lag"].notna() & (x["me_lag"] > 0)]
    return {ym: g.drop_duplicates("permno").set_index("permno") for ym, g in x.groupby("ym")}


@lru_cache(maxsize=1)
def documentation() -> pd.DataFrame:
    return pd.read_csv(OSAP / "SignalDoc.csv").set_index("Acronym")


def standardize(v: pd.Series, winsorize: bool) -> pd.Series:
    """Winsorize at 1% and 99%, fill missing values with the mean (median for 0/1 signals), scale to mean 0 and sd 1."""
    v = v.astype(float).replace([np.inf, -np.inf], np.nan)  # the 2026.10 release has infinities in 38 signals
    if v.notna().sum() == 0:
        return v
    if winsorize:  # the authors' file leaves the lower tail alone when the month's minimum is positive
        v = v.clip(v.quantile(0.01) if v.min() <= 0 else -np.inf, v.quantile(0.99))
    indicator = set(np.round(v.dropna().unique(), 12)) <= {0.0, 1.0}
    v = v.fillna(v.median() if indicator else v.mean())
    sd = v.std(ddof=1)
    return (v - v.mean()) / sd if sd > 0 else v * np.nan


def build_month(date: pd.Timestamp, names: list[str]) -> pd.DataFrame:
    prior, u, doc = date - pd.DateOffset(months=1), crsp()[date.year * 100 + date.month], documentation()
    wanted = {n: ALIAS.get(n, n) for n in names if n not in FROM_CRSP}
    have = set(pq.ParquetFile(OSAP / "Predictors.parquet").schema_arrow.names)
    s = pq.read_table(OSAP / "Predictors.parquet", columns=["permno", "yyyymm", *sorted(set(wanted.values()) & have)],
                      filters=[("yyyymm", "==", prior.year * 100 + prior.month)]).to_pandas()
    if s.empty:
        raise ValueError(f"Predictors.parquet has no rows for {prior:%Y-%m}, which the {date:%Y-%m} forecast needs")
    s = s.drop_duplicates("permno").set_index("permno").reindex(u.index)
    out = {"permno": u.index, "exchcd": u["exchcd"].to_numpy(), "me": u["me_lag"].to_numpy(), "ret": u["ret"].to_numpy()}
    raw = {"LogSize": np.log(u["me_lag"]), "LogPrice": np.log(u["prc_lag"].abs()), "ShortTermReversal": u["ret_lag"]}
    for n in names:
        if n in FROM_CRSP:
            out[n] = standardize(raw[n], True).to_numpy()
            continue
        c = wanted[n]
        if c not in s:
            out[n] = np.full(len(u), np.nan)
            continue
        form, sign = (doc["Cat.Form"].get(c, "continuous"), doc["Sign"].get(c, 1.0))
        out[n] = standardize(s[c], form != "discrete").to_numpy() * (np.sign(sign) if sign and np.isfinite(sign) else 1.0)
    return pd.DataFrame(out)


def rank_correlations(theirs: pd.DataFrame, ours: pd.DataFrame) -> pd.DataFrame:
    """Every signal of theirs (rows) against every signal of ours (columns), on the stocks in both. Index: permno."""
    both = theirs.index.intersection(ours.index)
    a, b = theirs.loc[both].rank(), ours.loc[both].rank()
    with np.errstate(all="ignore"):  # a signal that is missing or constant this month gives NaN
        c = np.corrcoef(a.to_numpy(), b.to_numpy(), rowvar=False)[: a.shape[1], a.shape[1] :]
    return pd.DataFrame(c, index=a.columns, columns=b.columns)


def mislabeled(corr: pd.DataFrame) -> dict[str, str]:
    """Signals of theirs that one of ours matches at 0.95 or more under another name, and at least 0.02 better than under
    their own. Signals that changed between releases match nothing that closely, so they don't show up here."""
    best, own = corr.max(axis=1), pd.Series(np.diag(corr), index=corr.index)
    wrong = (best >= 0.95) & (best - own >= 0.02)  # False when we don't have the signal at all, as with IdioRisk
    return {n: corr.loc[n].idxmax() for n in corr.index[wrong]}


def unmatched(corr: pd.DataFrame) -> list[str]:
    """Signals with no usable match under their own name (except those the release lacks), or with the opposite sign."""
    own = pd.Series(np.diag(corr), index=corr.index).drop(list(NOT_IN_RELEASE), errors="ignore")
    return own.index[own.isna() | (own < 0)].tolist()


def check_names(months: pd.DatetimeIndex = CHECK_MONTHS) -> None:
    """Stop if a signal of the authors' panel looks like another signal of ours, has no counterpart or has the opposite sign.
    Uses no returns.

    Writes results/signal_match.csv: how closely each signal matches under its own name, and the best match under another.
    """
    q = panel()
    found = []
    for m in months:
        t = q.months.index(m)
        theirs = pd.DataFrame(q.block(t, np.arange(len(q.names))), index=q.permno[q.rows(t)].astype("int64"), columns=q.names)
        found.append(rank_correlations(theirs, build_month(m, q.names).set_index("permno")[q.names]))
    corr = pd.concat(found).groupby(level=0, sort=False).median()
    wrong = mislabeled(corr)
    if wrong:
        raise SystemExit(f"these signals of the authors' panel match another of ours better, so ALIAS is probably wrong: {wrong}")
    if unmatched(corr):
        raise SystemExit(f"these signals can't be compared with the authors' panel, or have the opposite sign: {unmatched(corr)}")
    others = corr.mask(np.eye(len(corr), dtype=bool)).dropna(how="all")
    pd.DataFrame({"release_column": ["" if n in FROM_CRSP else ALIAS.get(n, n) for n in corr.index], "rank_correlation": np.diag(corr)}, index=corr.index).join(
        pd.DataFrame({"closest_other": others.idxmax(axis=1), "closest_other_correlation": others.max(axis=1)})).to_csv(C.RESULTS / "signal_match.csv", index_label="signal", float_format="%.4f")
    print("names checked against the authors' panel in", len(months), "months", flush=True)


def main(last: str, folder: Path) -> None:
    check_names()
    names = panel().names
    absent = [n for n in names if n not in FROM_CRSP and ALIAS.get(n, n) not in pq.ParquetFile(OSAP / "Predictors.parquet").schema_arrow.names]
    print("not in the signal file, so missing throughout:", absent or "none", flush=True)
    months = list(pd.date_range("1960-01-01", f"{last[:4]}-{last[4:]}-01", freq="MS"))
    frames = Parallel(n_jobs=min(6, C.N_JOBS), batch_size=8)(delayed(build_month)(m, names) for m in months)
    usable = pd.Series([int(f[names].notna().all().sum()) for f in frames], [m.year for m in months])
    print("fewest usable signals in a month, by year:", usable.groupby(level=0).min().to_dict(), flush=True)
    write_panel(frames, months, names, folder)
    print(len(months), "months,", sum(map(len, frames)), "rows ->", folder)


if __name__ == "__main__":
    from build_panel import main  # imported by name, so the worker processes can load the cached functions
    main(sys.argv[1], Path(sys.argv[2]))
