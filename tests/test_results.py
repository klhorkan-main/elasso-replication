"""The committed results say what the paper says. These read files only, so they run without the data."""
import json

import pandas as pd

from elasso import config as C


def load(name):
    return json.loads((C.RESULTS / name).read_text())


def test_every_printed_number_is_reproduced():
    t = pd.read_csv(C.RESULTS / "reproduction.csv", dtype={"printed": str})
    assert len(t) == 314
    for s, v in zip(t["printed"], t["as_coded"]):
        d = len(s.split(".")[1]) if "." in s else 0
        assert f"{v:.{d}f}".replace("-0." + "0" * d, "0." + "0" * d) == s, (s, v)
    assert t["eq14_matches"].sum() < 314


def test_primary_comparison_is_equivalent_and_uses_the_reproduced_portfolio():
    r, t = load("comparison.json"), pd.read_csv(C.RESULTS / "reproduction.csv")
    printed = t[(t["table"] == "Table 3 (E-LASSO row)") & (t["stat"] == "sharpe")]["as_coded"].iloc[0]
    assert abs(r["models"]["e_lasso"]["sharpe"] - printed) < 1e-6
    for k in ("vs_no_lasso_half", "vs_no_lasso_est"):
        assert r["primary"][k]["d_sharpe"]["equivalent"] and r["primary"][k]["d_r2csos"]["equivalent"]


def test_eq14_comparison_uses_the_eq14_portfolio_and_is_not_equivalent():
    r = load("comparison.json")["eq14"]
    assert abs(r["model"]["sharpe"] - load("shift.json")["performance_eq14"]["sharpe"]) < 1e-9
    assert not any(r[k]["d_sharpe"]["equivalent"] for k in ("vs_no_lasso_half", "vs_no_lasso_est"))
