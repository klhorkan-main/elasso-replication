"""Reproduce the paper's printed numbers: Tables 1, 3, 4, AIII and AIV, the encompassing test and footnote 26.

Writes results/reproduction.csv (every printed number beside ours, under both C-LASSO alignments), results/table4.csv and
results/shift.json (what the alignment changes).
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from common import lasso_fit, plain_fit, save
from elasso import config as C, evaluate as E, factors as F, inference as I, payoffs as Y, pipeline as P

W = C.WINDOWS
COLS = ["vol", "r2csos", "delta", "t_delta0", "t_delta1", "r2csmz"]
PAYOFF_WINDOW = ("1969-12-01", "2021-11-01")  # payoffs at month t price month t+1


def decimals(printed: str) -> int:
    return len(printed.split(".")[1]) if "." in printed else 0


def ours(f, w, alignment: str) -> tuple[dict, dict]:
    """{(table, row, stat): value} and the monthly series by theta window."""
    out = {}
    for table, fc in (("AIII Panel A (S-LASSO)", f), ("Table 1 Panel A (S-WLS)", w)):
        for lab, win in W.items():
            row = E.accuracy_row(E.evaluate(P.s_forecast(fc, win)))
            out |= {(table, lab, c): row[c] for c in COLS}
    s, sel = P.s_forecast(f), f.sel_coded if alignment == "coded" else f.sel_eq14
    c = P.c_forecast(f, sel)
    row = E.accuracy_row(E.evaluate(c))
    out |= {("AIII Panel B (C-LASSO)", "all", k): row[k] for k in COLS}
    series = {}
    for lab, win in W.items():
        fc, theta = P.blend(f, s, c, window=win)
        series[lab] = E.evaluate(fc)
        row = E.accuracy_row(series[lab])
        out |= {("Table 1 Panel B (E-LASSO)", lab, k): row[k] for k in COLS}
        if win is None:
            th = theta.loc[C.START:C.END, "theta"]
            se = E.hac_se(th)
            out |= {("Encompassing test", "S vs. C", k): v for k, v in (("theta", th.mean()), ("t_theta0", th.mean() / se), ("t_theta1", (th.mean() - 1) / se))}
            pay = Y.table_sample(Y.monthly_payoffs(f, sel, theta), f)
    out |= {("Table 3 (E-LASSO row)", "Expanding", k): v for k, v in E.performance(series["all"]["ls"]).items()}
    fm = Y.fama_macbeth(pay, *PAYOFF_WINDOW)
    out |= {("Table AIV (average payoffs)", n, "payoff"): v for n, v in fm["payoff"].items()}
    t = fm["t"].abs()
    cut = {"|t| > 3": 3, "Bonferroni": norm.ppf(1 - 0.05 / (2 * len(t))), "|t| > 1.96": 1.96}
    out |= {("Fn. 26 counts", "Signals", k): int((t > v).sum()) for k, v in cut.items()}
    return out, series


def table4(ls: dict) -> pd.DataFrame:
    rows = []
    for model, x in F.load_models().items():
        x = x.loc[C.START:C.END]
        for name, r in ls.items():
            ols, nw = F.spanning(r, x), F.spanning(r, x, se_type="hac", lag=12, prewhite=False)
            rows.append({"model": "CAPM" if model == "_market" else model, "series": name, "months": ols.n, "alpha": ols.alpha_annual, "t_ols": ols.t[0], "t_nw12": nw.t[0], "r2": 100 * ols.r2,
                         **{f"b_{n}": ols.loading(n) for n in ols.names}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    f, w = lasso_fit(), plain_fit()
    coded, m = ours(f, w, "coded")
    eq14, m14 = ours(f, w, "eq14")
    t = pd.read_csv(C.ROOT / "reference" / "printed_values.csv", dtype={"printed": str})
    for name, got in (("as_coded", coded), ("eq14", eq14)):
        t[name] = [got[(a, b, c)] for a, b, c in zip(t["table"], t["row"], t["stat"])]
        t[f"{name}_matches"] = [abs(round(v, decimals(s)) - float(s)) < 1e-9 for v, s in zip(t[name], t["printed"])]
    t.to_csv(C.RESULTS / "reproduction.csv", index=False, float_format="%.8g")
    table4({"E-LASSO": m["all"]["ls"], "E-LASSO (eq. 14)": m14["all"]["ls"], "No LASSO": E.evaluate(P.no_lasso(w))["ls"]}).to_csv(C.RESULTS / "table4.csv", index=False, float_format="%.6g")
    save("shift.json", {"printed_numbers": len(t), "matching_as_coded": int(t["as_coded_matches"].sum()), "matching_eq14": int(t["eq14_matches"].sum()),
                        "by_table": {k: {"as_coded": int(g["as_coded_matches"].sum()), "eq14": int(g["eq14_matches"].sum()), "printed": len(g)} for k, g in t.groupby("table")},
                        "performance_as_coded": E.performance(m["all"]["ls"]), "performance_eq14": E.performance(m14["all"]["ls"]), "as_coded_minus_eq14": I.compare(m["all"], m14["all"]),
                        "median_selected": {"as_coded": float(np.median(f.sel_coded[1:-1].sum(1))), "eq14": float(np.median(f.sel_eq14[1:-1].sum(1)))}})
    print(t.groupby("table")[["as_coded_matches", "eq14_matches"]].agg(["sum", "size"]).to_string())
