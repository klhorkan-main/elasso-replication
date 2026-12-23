"""What do the LASSO steps add? E-LASSO against the same pipeline with the LASSO removed.

  python scripts/ablation.py PART [PART ...]     (no argument runs every part; they are independent)

  main         the comparison, the same under eq. 14, the theta-window and decile variants, and the step-by-step factorial
  averaging    how the result depends on how many months of slopes are averaged
  mechanism    how much the LASSO selects, and how close the forecasts are with and without it
  slices       size groups, equal weights, subperiods, recessions
  steps        each step on its own, ridge in place of least squares, and the 1960s, before the paper's evaluation starts
  universes    both models refit on restricted stock universes, with ridge alongside
  trading      turnover and assumed trading costs
"""
import sys

import numpy as np
import pandas as pd

from common import lasso_fit, plain_fit, save
from elasso import config as C, evaluate as E, inference as I, pipeline as P
from elasso.panel import panel

RECESSIONS = [("1969-12", "1970-11"), ("1973-11", "1975-03"), ("1980-01", "1980-07"), ("1981-07", "1982-11"), ("1990-07", "1991-03"),
              ("2001-03", "2001-11"), ("2007-12", "2009-06"), ("2020-02", "2020-04")]  # NBER


def forecasts() -> dict:
    f, w = lasso_fit(), plain_fit()
    return {"e_lasso": P.e_lasso(f), "no_lasso_half": P.no_lasso(w), "no_lasso_est": P.no_lasso(w, None)}


def summary(m: pd.DataFrame) -> dict:
    return {**E.performance(m["ls"]), **E.accuracy_row(m)}


def against_both(m: dict, model: str = "e_lasso") -> dict:
    return {f"vs_{k}": I.compare(m[model], m[k]) for k in ("no_lasso_half", "no_lasso_est")}


def main():
    f, w, fc = lasso_fit(), plain_fit(), forecasts()
    m = {k: E.evaluate(v) for k, v in fc.items()}
    pd.concat({k: v[["ls", "r2csos"]] for k, v in m.items()}, axis=1).to_csv(C.RESULTS / "monthly_series.csv", float_format="%.8g")
    out = {"models": {k: summary(v) for k, v in m.items()}, "primary": against_both(m), "variants": {}}
    for win in (36, 60, 120):
        out["variants"][f"theta_{win}_months"] = I.compare(E.evaluate(P.e_lasso(f, window=win)), E.evaluate(P.no_lasso(w, None, win)))
    d = {k: E.evaluate(v, breaks=E.DECILES)[["ls"]] for k, v in fc.items()}
    out["variants"] |= {"deciles_theta_half": I.compare(d["e_lasso"], d["no_lasso_half"]), "deciles_theta_est": I.compare(d["e_lasso"], d["no_lasso_est"])}
    m["e_lasso_eq14"] = E.evaluate(P.e_lasso(f, "eq14"))
    out["eq14"] = {"model": summary(m["e_lasso_eq14"]), **against_both(m, "e_lasso_eq14")}
    save("comparison.json", out)

    s = {"wls": P.s_forecast(w), "lasso": P.s_forecast(f)}
    c = {"mean": P.c_forecast(f, P.mean_selection(f)), "lasso_coded": P.c_forecast(f, f.sel_coded), "lasso_eq14": P.c_forecast(f, f.sel_eq14)}
    cell = {(a, b, th): E.evaluate(P.blend(f, s[a], c[b], theta=0.5 if th == "half" else None)[0]) for a in s for b in c for th in ("half", "est")}
    steps = {}
    for th in ("half", "est"):
        steps |= {f"S step | C={b} | theta={th}": I.compare(cell["lasso", b, th], cell["wls", b, th]) for b in c}
        steps |= {f"C step ({b}) | S={a} | theta={th}": I.compare(cell[a, b, th], cell[a, "mean", th]) for a in s for b in ("lasso_coded", "lasso_eq14")}
    save("factorial.json", {"cells": {"|".join(k): {"sharpe": E.sharpe(v["ls"]), "r2csos": v["r2csos"].mean(), "delta": v["delta"].mean()} for k, v in cell.items()}, "steps": steps,
                            "s_step_alone": {k: summary(E.evaluate(v)) for k, v in s.items()}, "c_step_alone": {k: summary(E.evaluate(v)) for k, v in c.items()}})


def averaging():
    f, w = lasso_fit(), plain_fit()
    c, rows = P.c_forecast(f, f.sel_coded), []
    for name, x in (("lasso", f), ("wls", w)):
        for lab, win in C.WINDOWS.items():
            m = E.evaluate(P.blend(f, P.s_forecast(x, win), c)[0])
            rows.append({"s_step": name, "months_averaged": lab, "sharpe": E.sharpe(m["ls"]), "r2csos": m["r2csos"].mean(), "delta": m["delta"].mean()})
    pd.DataFrame(rows).to_csv(C.RESULTS / "averaging.csv", index=False, float_format="%.6g")
    print("wrote averaging.csv")


def vw_corr(a, b, me) -> float:
    w = me / me.sum()
    a, b = a - w @ a, b - w @ b
    return float(w @ (a * b) / np.sqrt((w @ a**2) * (w @ b**2)))


def mechanism():
    p, f, w = panel(), lasso_fit(), plain_fit()
    s, sw = P.s_forecast(f), P.s_forecast(w)
    c, cm = P.c_forecast(f, f.sel_coded), P.c_forecast(f, P.mean_selection(f))
    e, theta = P.blend(f, s, c)
    use = [t for t in e if C.START <= str(p.months[t].date()) <= C.END]
    share = []
    for t in use:
        q, th = p.me[p.rows(t)] / p.me[p.rows(t)].sum(), theta["applied_next_month"].loc[p.months[t - 1]]
        var = lambda x: q @ (x - q @ x) ** 2
        vs, vc = var((1 - th) * s[t]), var(th * c[t])
        share.append(vs / (vs + vc))
    kept, avail = (np.nan_to_num(f.coef[use, 1:]) != 0).sum(1), (~np.isnan(f.coef[use, 1:])).sum(1)
    last = use[-1]
    a, b = P.average(f.coef)[last, 1:], P.average(w.coef)[last, 1:]
    ok = ~np.isnan(a) & ~np.isnan(b)
    me = {t: p.me[p.rows(t)] for t in use}
    save("mechanism.json", {
        "s_lasso_kept_median": np.median(kept), "signals_available_median": np.median(avail), "s_lasso_kept_p10_p90": list(np.percentile(kept, [10, 90])),
        "c_lasso_kept_median": np.median(f.sel_eq14[use].sum(1)), "c_mean_signals_median": np.median(P.mean_selection(f)[use].sum(1)),
        "averaged_slopes_nonzero_last_month": int((a[ok] != 0).sum()), "averaged_slopes_available_last_month": int(ok.sum()),
        "averaged_slopes_corr_last_month": np.corrcoef(a[ok], b[ok])[0, 1], "averaged_slopes_norm_ratio_last_month": np.linalg.norm(a[ok]) / np.linalg.norm(b[ok]),
        "s_forecast_corr_median": np.median([vw_corr(s[t], sw[t], me[t]) for t in use]), "c_forecast_corr_median": np.median([vw_corr(c[t], cm[t], me[t]) for t in use]),
        "theta_mean": theta["theta"].loc[C.START:C.END].mean(), "s_share_of_blend_variance_median": np.median(share),
        "effective_stocks_median": np.median([x.sum() ** 2 / (x**2).sum() for x in me.values()]), "stocks_median": np.median([len(x) for x in me.values()])})


def slices():
    p, fc = panel(), forecasts()
    m = {k: E.evaluate(v) for k, v in fc.items()}
    i = m["e_lasso"].index
    rec = np.zeros(len(i), bool)
    for a, b in RECESSIONS:
        rec |= (i >= pd.Timestamp(a)) & (i <= pd.Timestamp(b))
    out = {name: against_both({k: v[mask] for k, v in m.items()}) for name, mask in
           (("1970-1999", i.year <= 1999), ("2000-2021", i.year >= 2000), ("recessions", rec), ("expansions", ~rec))}
    names, ls = ("micro", "small", "large", "mega", "equal_weighted"), {k: {} for k in fc}
    for k, forecast in fc.items():
        for t in forecast:
            if p.months[t] not in i:
                continue
            g, (y, me, ex) = forecast[t], p.stocks(t)
            group, row = np.digitize(me, np.quantile(me[ex == 1], (0.2, 0.5, 0.8))), {}
            for j, name in enumerate(names[:4]):  # quintiles within the size group
                r, v, h = y[group == j], me[group == j], g[group == j]
                lo, hi = np.quantile(h, E.QUINTILES)
                row[name] = v[h >= hi] @ r[h >= hi] / v[h >= hi].sum() - v[h <= lo] @ r[h <= lo] / v[h <= lo].sum()
            short, long_ = E.legs(g, ex)
            row["equal_weighted"] = y[long_].mean() - y[short].mean()
            ls[k][p.months[t]] = row
    ls = {k: pd.DataFrame(v).T.sort_index() for k, v in ls.items()}
    save("slices.json", {**{n: against_both({k: v[[n]].set_axis(["ls"], axis=1) for k, v in ls.items()}) for n in names}, **out})


def steps():
    f, w, r = lasso_fit(), plain_fit(), plain_fit("ridge")
    s = {"s_lasso": P.s_forecast(f), "s_wls": P.s_forecast(w)}
    c = {"c_lasso_coded": P.c_forecast(f, f.sel_coded), "c_lasso_eq14": P.c_forecast(f, f.sel_eq14), "c_mean": P.c_forecast(f, P.mean_selection(f))}
    m = {k: E.evaluate(v) for k, v in {**s, **c}.items()}
    fc = {**forecasts(), "ridge_half": P.no_lasso(r), "ridge_est": P.no_lasso(r, None)}
    b = {k: E.evaluate(v) for k, v in fc.items()}
    early = {k: E.evaluate(v, start="1961-01-01", end="1969-12-01") for k, v in fc.items()}
    save("steps.json", {
        "alone": {"s_lasso_minus_s_wls": I.compare(m["s_lasso"], m["s_wls"]), **{f"{k}_minus_c_mean": I.compare(m[k], m["c_mean"]) for k in ("c_lasso_coded", "c_lasso_eq14")}},
        "ridge": {f"e_lasso_minus_{k}": I.compare(b["e_lasso"], b[k]) for k in ("ridge_half", "ridge_est")},
        "1961-1969": {f"e_lasso_minus_{k}": I.compare(early["e_lasso"], early[k]) for k in fc if k != "e_lasso"}})


def universes():
    rows = []
    for u in (None, "nyse", "above_nyse_p20", "above_nyse_p50", "top1000", "top500", "top200"):
        f, w, r = lasso_fit(u), plain_fit("wls", u), plain_fit("ridge", u)
        m = {k: E.evaluate(fc, x.idx) for k, x, fc in (("e_lasso", f, P.e_lasso(f)), ("no_lasso", w, P.no_lasso(w)), ("ridge", r, P.no_lasso(r)))}
        row = {"universe": u or "all"}
        for k, v in m.items():
            row |= {f"{k}_sharpe": E.sharpe(v["ls"]), f"{k}_r2": v["r2csos"].mean(), f"{k}_r2_median": v["r2csos"].median()}
        for k in ("no_lasso", "ridge"):
            c = I.compare(m["e_lasso"], m[k])
            row |= {f"e_minus_{k}_sharpe": c["d_sharpe"]["est"], f"e_minus_{k}_t": c["d_sharpe"]["t"], f"e_minus_{k}_r2": c["d_r2csos"]["est"], f"e_minus_{k}_t_r2": c["d_r2csos"]["t"]}
        rows.append(row)
        print(u, flush=True)
    pd.DataFrame(rows).to_csv(C.RESULTS / "universes.csv", index=False, float_format="%.6g")


def trading():
    out = {}
    for k, v in forecasts().items():
        d = E.trading(v)
        out[k] = {"turnover_both_legs": d["turnover"].mean(), "gross_sharpe": E.sharpe(d["ls"]), "net_sharpe_tiered": E.sharpe(d["ls"] - d["cost"]), "cost_percent_a_year": 12 * d["cost"].mean()}
    save("trading.json", {"assumed_cost_percent_per_side_micro_small_large_mega": list(E.COST_BY_SIZE), "models": out})


if __name__ == "__main__":
    parts = {f.__name__: f for f in (main, averaging, mechanism, slices, steps, universes, trading)}
    for name in sys.argv[1:] or parts:
        parts[name]()
