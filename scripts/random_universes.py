"""How few stocks does it take for the LASSO to matter? Both models, and ridge, refit on random draws of N stocks.

  python scripts/random_universes.py [N ...]    default 300 500 1000 2000, five draws each
"""
import sys

import numpy as np
import pandas as pd

from common import cache_folder
from elasso import config as C, evaluate as E, inference as I, pipeline as P
from elasso.panel import panel

DRAWS = range(1, 6)


def draw(n: int, seed: int) -> dict:
    """One random key per stock for the whole sample; each month keeps the n smallest among the stocks alive then."""
    p = panel()
    ids = np.unique(p.permno)
    key = np.random.default_rng([20261107, 9, seed]).random(len(ids))
    return {t: np.sort(np.argsort(key[np.searchsorted(ids, p.permno[p.rows(t)])], kind="stable")[:n]) for t in range(len(p.months))}


def run(n: int) -> pd.DataFrame:
    rows = []
    for seed in DRAWS:
        u = draw(n, seed)
        f, w, r = P.fit("lasso", u), P.fit("wls", u, select=False), P.fit("ridge", u, select=False)
        m = {"e_lasso": E.evaluate(P.e_lasso(f), u), "no_lasso_half": E.evaluate(P.no_lasso(w), u), "no_lasso_est": E.evaluate(P.no_lasso(w, None), u),
             "ridge_half": E.evaluate(P.no_lasso(r), u), "ridge_est": E.evaluate(P.no_lasso(r, None), u)}
        row = {"stocks": n, "draw": seed}
        for k, v in m.items():
            row |= {f"{k}_sharpe": E.sharpe(v["ls"]), f"{k}_r2": v["r2csos"].mean(), f"{k}_r2_median": v["r2csos"].median()}
        for k in list(m)[1:]:
            c = I.compare(m["e_lasso"], m[k])
            row |= {f"e_minus_{k}_sharpe": c["d_sharpe"]["est"], f"e_minus_{k}_t": c["d_sharpe"]["t"], f"e_minus_{k}_return_t": np.divide(*I.mean_diff(m["e_lasso"]["ls"] - m[k]["ls"]))}
        rows.append(row)
        print(n, seed, flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [300, 500, 1000, 2000]
    folder = cache_folder("evaluate", "inference")
    for n in sizes:
        run(n).to_csv(folder / f"random_{n}.csv", index=False)
    done = [pd.read_csv(q) for q in sorted(folder.glob("random_*.csv"), key=lambda q: int(q.stem.split("_")[1]))]
    pd.concat(done).to_csv(C.RESULTS / "random_universes.csv", index=False, float_format="%.6g")
