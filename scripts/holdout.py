"""The comparison on an independently rebuilt panel, and on 2022-2025, which the paper's sample doesn't cover.

  ELASSO_PANEL=path/to/rebuilt/panel python scripts/holdout.py

The panel comes from rebuild/build_panel.py and must run through 2025-12. Everything is estimated in real time, so results
through 2021 are the same whether or not the later months are present.
"""
from common import lasso_fit, plain_fit, save
from elasso import config as C, evaluate as E, inference as I, pipeline as P
from elasso.panel import panel

if __name__ == "__main__":
    last = str(panel().months[-1].date())
    if last < "2025-12-01":
        raise SystemExit(f"the panel ends {last}; point ELASSO_PANEL at a rebuilt panel through 2025-12")
    f, w = lasso_fit(), plain_fit()
    fc = {"e_lasso": P.e_lasso(f), "no_lasso_half": P.no_lasso(w), "no_lasso_est": P.no_lasso(w, None)}
    m = {k: E.evaluate(v, start=C.START, end=last) for k, v in fc.items()}
    m["e_lasso"][["ls"]].join({k: m[k]["ls"].rename(k) for k in ("no_lasso_half", "no_lasso_est")}.values()).rename(columns={"ls": "e_lasso"}).to_csv(C.RESULTS / "monthly_series_rebuilt.csv", float_format="%.8g")
    out = {}
    for name, (a, b) in {"1970-2021": (C.START, C.END), "2022-2025": ("2022-01-01", last), "2022-2024": ("2022-01-01", "2024-12-01")}.items():
        x = {k: v.loc[a:b] for k, v in m.items()}
        out[name] = {"models": {k: {**E.performance(v["ls"]), "r2csos": v["r2csos"].mean()} for k, v in x.items()}, **{f"vs_{k}": I.compare(x["e_lasso"], x[k]) for k in ("no_lasso_half", "no_lasso_est")}}
    save("holdout.json", out)
