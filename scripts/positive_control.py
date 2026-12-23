"""Positive control: when only a few signals carry a premium, does selection help, and does E-LASSO's selection help?

  python scripts/positive_control.py K:SEED [K:SEED ...]    run cases, one JSON file each in the cache
  python scripts/positive_control.py summary                collect them into results/positive_control.{csv,json}

The reported cases are K in 5, 20 and seeds 41 to 50. Each takes about a minute.
E-LASSO is run with the C step's alignment as coded and as eq. 14 states it. The selector isn't blended, so it's also
compared with S-WLS alone, the same averaged slopes without the selection.
"""
import json
import sys

import numpy as np
import pandas as pd

from common import cache_folder, lasso_fit, plain_fit, save
from elasso import config as C, evaluate as E, inference as I, pipeline as P, simulate as S

CASES = [(k, seed) for k in (5, 20) for seed in range(41, 51)]


def folder():
    return cache_folder("evaluate", "inference", "simulate")


def arms(f: P.Fit, w: P.Fit, y=None) -> tuple[dict, dict]:
    """Every arm's forecasts and its monthly evaluation."""
    fc = {"e_lasso": P.e_lasso(f), "no_lasso_half": P.no_lasso(w), "no_lasso_est": P.no_lasso(w, None), "selector": S.selector_forecast(w),
          "e_lasso_eq14": P.e_lasso(f, "eq14"), "s_wls": P.s_forecast(w)}
    return fc, {k: E.evaluate(v, y=y) for k, v in fc.items()}


def gaps(m: dict) -> dict:
    """R2 gaps over the better of the two no-LASSO blends, and the selector's gap over S-WLS alone."""
    best = max(("no_lasso_half", "no_lasso_est"), key=lambda k: m[k]["r2csos"].mean())
    out = {"best_no_lasso": best, **{f"{k}_r2": v["r2csos"].mean() for k, v in m.items()}, **{f"{k}_sharpe": E.sharpe(v["ls"]) for k, v in m.items()}}
    for name, a, b in (("e_lasso", "e_lasso", best), ("selector", "selector", best), ("e_lasso_eq14", "e_lasso_eq14", best), ("s_wls", "s_wls", best),
                       ("selector_vs_s_wls", "selector", "s_wls")):
        if not m[a].index.equals(m[b].index):
            raise ValueError(f"{a} and {b} cover different months")
        est, se = I.mean_diff(m[a]["r2csos"] - m[b]["r2csos"])
        out |= {f"{name}_gap": est, f"{name}_t": est / se}
    return out


def run(k: int, seed: int):
    path = folder() / f"control_{k}_{seed}.json"
    if path.exists():
        return
    beta = S.planted_premia(k, seed)
    y = S.planted_returns(beta, plain_fit(), seed)
    fc, m = arms(P.fit("lasso", y=y), P.fit("wls", y=y, select=False), y)
    row = {"k": k, "seed": seed, **gaps(m), **{f"{a}_corr_truth": S.corr_with_truth(v, beta, C.START) for a, v in fc.items()}}
    path.write_text(json.dumps(row, default=float))
    print(k, seed, round(row["selector_gap"], 3), round(row["e_lasso_gap"], 3), flush=True)


def helps(g: pd.DataFrame, name: str) -> int:
    """Panels where the R2 gap is at least 0.05 with a t-statistic of at least 2."""
    return int(((g[f"{name}_gap"] >= 0.05) & (g[f"{name}_t"] >= 2)).sum())


def summary():
    d = pd.DataFrame([json.loads((folder() / f"control_{k}_{s}.json").read_text()) for k, s in CASES])
    if d.isna().any(axis=None) or "selector_vs_s_wls_gap" not in d:
        raise ValueError(f"some cases were saved by an older version of this script; delete {folder()}/control_*.json and rerun them")
    d.to_csv(C.RESULTS / "positive_control.csv", index=False, float_format="%.6g")
    out = {}
    for k, g in d.groupby("k"):
        out[f"{k} signals planted"] = {
            "seeds": len(g), **{f"{a}_{b}_mean": g[f"{a}_{b}"].mean() for a in ("selector", "e_lasso", "e_lasso_eq14", "s_wls") for b in ("gap", "t", "corr_truth")},
            "selector_gap_sd": g["selector_gap"].std(), "seeds_where_selection_helps": helps(g, "selector"), "seeds_where_e_lasso_helps": helps(g, "e_lasso"),
            "seeds_where_e_lasso_eq14_helps": helps(g, "e_lasso_eq14"), "seeds_where_s_wls_helps": helps(g, "s_wls"),
            **{f"selector_vs_s_wls_{b}_mean": g[f"selector_vs_s_wls_{b}"].mean() for b in ("gap", "t")}, "selector_vs_s_wls_gap_sd": g["selector_vs_s_wls_gap"].std(),
            "seeds_where_selection_beats_s_wls": helps(g, "selector_vs_s_wls")}
    out["real data"] = gaps(arms(lasso_fit(), plain_fit())[1])
    save("positive_control.json", out)


if __name__ == "__main__":
    for a in sys.argv[1:] or [f"{k}:{s}" for k, s in CASES] + ["summary"]:
        summary() if a == "summary" else run(*map(int, a.split(":")))
