"""Positive control: when only a few signals carry a premium, does selection help, and does E-LASSO's selection help?

  python scripts/positive_control.py K:SEED [K:SEED ...]    run cases, one JSON file each in the cache
  python scripts/positive_control.py summary                collect them into results/positive_control.{csv,json}

The reported cases are K in 5, 20 and seeds 41 to 50. Each takes about a minute.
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


def arms(f: P.Fit, w: P.Fit, y=None) -> dict:
    fc = {"e_lasso": P.e_lasso(f), "no_lasso_half": P.no_lasso(w), "no_lasso_est": P.no_lasso(w, None), "selector": S.selector_forecast(w)}
    return fc, {k: E.evaluate(v, y=y) for k, v in fc.items()}


def gaps(m: dict) -> dict:
    """R2 gaps over the better of the two no-LASSO blends."""
    best = max(("no_lasso_half", "no_lasso_est"), key=lambda k: m[k]["r2csos"].mean())
    out = {"best_no_lasso": best, **{f"{k}_r2": v["r2csos"].mean() for k, v in m.items()}, **{f"{k}_sharpe": E.sharpe(v["ls"]) for k, v in m.items()}}
    for k in ("e_lasso", "selector"):
        est, se = I.mean_diff(m[k]["r2csos"] - m[best]["r2csos"])
        out |= {f"{k}_gap": est, f"{k}_t": est / se}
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


def summary():
    d = pd.DataFrame([json.loads((folder() / f"control_{k}_{s}.json").read_text()) for k, s in CASES])
    d.to_csv(C.RESULTS / "positive_control.csv", index=False, float_format="%.6g")
    out = {}
    for k, g in d.groupby("k"):
        out[f"{k} signals planted"] = {"seeds": len(g), **{f"{a}_{b}_mean": g[f"{a}_{b}"].mean() for a in ("selector", "e_lasso") for b in ("gap", "t", "corr_truth")}, "selector_gap_sd": g["selector_gap"].std(),
                                       **{key: int(((g[f"{a}_gap"] >= 0.05) & (g[f"{a}_t"] >= 2)).sum())
                                          for a, key in (("selector", "seeds_where_selection_helps"), ("e_lasso", "seeds_where_e_lasso_helps"))}}
    out["real data"] = gaps(arms(lasso_fit(), plain_fit())[1])
    save("positive_control.json", out)


if __name__ == "__main__":
    for a in sys.argv[1:] or [f"{k}:{s}" for k, s in CASES] + ["summary"]:
        summary() if a == "summary" else run(*map(int, a.split(":")))
