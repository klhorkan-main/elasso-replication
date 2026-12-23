"""The comparison on an independently rebuilt panel, and on 2022-2025, which the paper's sample doesn't cover.

  ELASSO_PANEL=path/to/rebuilt/panel python scripts/holdout.py

The panel comes from rebuild/build_panel.py and must run through 2025-12. Everything is estimated in real time, so results
through 2021 are the same whether or not the later months are present.

The preset rule for 2022-2025 concerns E-LASSO as the authors coded it. The version under equation (14) (`eq14_vs_*` in
holdout.json, `e_lasso_eq14` in the monthly series) was added later, after the 2022-2025 results were known. It is descriptive.
"""
import pandas as pd

from common import lasso_fit, plain_fit, save
from elasso import config as C, evaluate as E, inference as I, pipeline as P
from elasso.panel import panel

if __name__ == "__main__":
    last = str(panel().months[-1].date())
    if last < "2025-12-01":
        raise SystemExit(f"the panel ends {last}; point ELASSO_PANEL at a rebuilt panel through 2025-12")
    f, w = lasso_fit(), plain_fit()
    bases = ("no_lasso_half", "no_lasso_est")
    fc = {"e_lasso": P.e_lasso(f), "no_lasso_half": P.no_lasso(w), "no_lasso_est": P.no_lasso(w, None), "e_lasso_eq14": P.e_lasso(f, "eq14")}
    m = {k: E.evaluate(v, start=C.START, end=last) for k, v in fc.items()}
    pd.DataFrame({k: v["ls"] for k, v in m.items()}).to_csv(C.RESULTS / "monthly_series_rebuilt.csv", float_format="%.8g")
    out = {}
    for name, (a, b) in {"1970-2021": (C.START, C.END), "2022-2025": ("2022-01-01", last), "2022-2024": ("2022-01-01", "2024-12-01")}.items():
        x = {k: v.loc[a:b] for k, v in m.items()}
        out[name] = {"models": {k: {**E.performance(v["ls"]), "r2csos": v["r2csos"].mean()} for k, v in x.items()}, **{f"vs_{k}": I.compare(x["e_lasso"], x[k]) for k in bases},
                     **{f"eq14_vs_{k}": I.compare(x["e_lasso_eq14"], x[k]) for k in bases}}
    save("holdout.json", out)
