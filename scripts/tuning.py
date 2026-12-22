"""Does a different penalty rule make the LASSO earn its place? Both LASSO steps are re-tuned month by month.

  python scripts/tuning.py [RULE ...]    cv5, cv5_ew, aicc_neff, cv5_group (needs industry.npy in the panel folder)
  python scripts/tuning.py summary       collect the finished rules into results/tuning.json

industry.npy holds one two-digit SIC code per panel row, known at the end of the prior month (from CRSP, not included).
"""
import hashlib
import sys

import numpy as np

from common import cached, lasso_fit, plain_fit, save
from elasso import config as C, evaluate as E, inference as I, pipeline as P
from elasso.panel import panel

RULES = ("cv5", "cv5_ew", "cv5_group", "aicc_neff")


def tuned(rule: str) -> P.Fit:
    groups = np.load(C.PANEL / "industry.npy") if rule == "cv5_group" else None
    if groups is not None and len(groups) != len(panel().ret):
        raise SystemExit(f"industry.npy has {len(groups)} rows and the panel has {len(panel().ret)}")
    name = f"lasso_{rule}" + ("" if groups is None else "_" + hashlib.sha256(groups.tobytes()).hexdigest()[:8])
    return cached(name, lambda: P.fit(f"lasso:{rule}", groups=groups))


def summary():
    w, p = plain_fit(), panel()
    ref = {k: E.evaluate(P.no_lasso(w, th)) for k, th in (("no_lasso_half", 0.5), ("no_lasso_est", None))}
    inside = np.array([C.START <= str(d.date()) <= C.END for d in p.months])
    out = {}
    for rule in ("aicc", *RULES):
        if rule == "cv5_group" and not (C.PANEL / "industry.npy").exists():
            continue
        f = lasso_fit() if rule == "aicc" else tuned(rule)
        m, s = E.evaluate(P.e_lasso(f)), E.evaluate(P.s_forecast(f))
        one = E.evaluate(P.s_forecast(f, 1))
        out[rule] = {"s_kept_median": np.median((np.nan_to_num(f.coef[inside, 1:]) != 0).sum(1)), "c_kept_median": np.median(f.sel_eq14[inside].sum(1)),
                     "sharpe": E.sharpe(m["ls"]), "r2csos": m["r2csos"].mean(), "delta": m["delta"].mean(),
                     "s_step_alone": {"one_month_r2csos": one["r2csos"].mean(), "averaged_r2csos": s["r2csos"].mean(), "averaged_sharpe": E.sharpe(s["ls"])},
                     **{f"vs_{k}": I.compare(m, v) for k, v in ref.items()}}
    save("tuning.json", out)


if __name__ == "__main__":
    ready = [r for r in RULES if r != "cv5_group" or (C.PANEL / "industry.npy").exists()]
    for name in sys.argv[1:] or [*ready, "summary"]:
        summary() if name == "summary" else tuned(name)
        print(name, "done", flush=True)
