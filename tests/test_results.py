"""The committed results say what the paper says. These read files only, so they run without the data."""
import json

import numpy as np
import pandas as pd

from elasso import config as C
from elasso.evaluate import sharpe
from elasso.inference import Z95, compare, mean_diff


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


def test_simulation_counts_and_gaps_follow_from_the_saved_panels():
    d, r = pd.read_csv(C.RESULTS / "positive_control.csv"), load("positive_control.json")
    assert sorted(zip(d["k"], d["seed"])) == [(k, s) for k in (5, 20) for s in range(41, 51)]
    assert (d["selector_vs_s_wls_gap"] - (d["selector_gap"] - d["s_wls_gap"])).abs().max() < 1e-5
    for k, g in d.groupby("k"):
        x = r[f"{k} signals planted"]
        for name, count in (("selector", "selection_helps"), ("e_lasso", "e_lasso_helps"), ("e_lasso_eq14", "e_lasso_eq14_helps"), ("s_wls", "s_wls_helps"),
                            ("selector_vs_s_wls", "selection_beats_s_wls")):
            assert abs(x[f"{name}_gap_mean"] - g[f"{name}_gap"].mean()) < 1e-5
            assert x[f"seeds_where_{count}"] == ((g[f"{name}_gap"] >= 0.05) & (g[f"{name}_t"] >= 2)).sum()


def test_simulation_script_agrees_with_the_main_results_on_real_returns():
    x, f, e = load("positive_control.json")["real data"], load("factorial.json"), load("comparison.json")
    assert abs(x["s_wls_r2"] - f["s_step_alone"]["wls"]["r2csos"]) < 1e-9
    assert abs(x["e_lasso_eq14_gap"] - e["eq14"]["vs_no_lasso_half"]["d_r2csos"]["est"]) < 1e-9


def verdict(sharpe_gap, t, r2_gap, r2_t):
    """The preset rule for 2022-2025."""
    if abs(sharpe_gap) <= 0.25 and abs(r2_gap) <= 0.10 and abs(t) < 2:
        return "tie holds"
    return "the LASSO adds" if (sharpe_gap >= 0.15 and t >= 2) or (r2_gap >= 0.05 and r2_t >= 2) else "inconclusive"


def rebuilt():
    return pd.read_csv(C.RESULTS / "monthly_series_rebuilt.csv", index_col=0, parse_dates=True)


def paired_t(d, lag=12):
    gap, se = mean_diff(d, lag)
    return gap / se


BASES = ("no_lasso_half", "no_lasso_est")


def check_record(record, months):
    """A superseded run's summary numbers agree with each other and with the rule."""
    for period, n in months.items():
        for k in BASES:
            a = record[period][f"vs_{k}"]
            d = a["d_sharpe"]
            assert a["months"] == n
            assert abs(a["sharpe_gap"] - (a["sharpe"][0] - a["sharpe"][1])) < 1e-9 and abs(a["r2csos_gap"] - (a["r2csos"][0] - a["r2csos"][1])) < 1e-9
            assert abs(d["t"] - d["est"] / d["se"]) < 1e-9 and max(abs(d["ci90"][i] - d["est"] - z * d["se"]) for i, z in enumerate((-Z95, Z95))) < 1e-9
            assert a["verdict"] == verdict(a["sharpe_gap"], a["paired_mean_t"]["lag12"], a["r2csos_gap"], a["r2csos_gap_t"])


def test_superseded_build():
    old = load("holdout_superseded_build.json")
    rule = old["rule"]
    assert old["status"].startswith("SUPERSEDED") and "swapped" in old["signal_names"]
    assert [rule[k] for k in ("sharpe_gap", "r2csos_gap", "tie_sharpe_gap", "tie_r2csos_gap", "t", "stricter_t", "lags", "primary_comparison")] == [0.15, 0.05, 0.25, 0.10, 2, 2.39, 12, "no_lasso_half"]
    check_record(old, {"2022-2025": 48, "2022-2024": 36})
    printed = {"no_lasso_half": (0.26, 2.53, 2.19, 1.53), "no_lasso_est": (0.21, 1.97, 1.52, 1.18)}  # as run, since they can't be recomputed
    for k, v in printed.items():
        a = old["2022-2025"][f"vs_{k}"]
        assert tuple(round(x, 2) for x in (a["sharpe_gap"], *(a["paired_mean_t"][lag] for lag in ("lag12", "lag6", "lag0")))) == v
    assert {(p, k) for p in ("2022-2025", "2022-2024") for k in BASES if old[p][f"vs_{k}"]["verdict"] == "the LASSO adds"} == {("2022-2025", "no_lasso_half")}


def test_swapped_names_are_on_record_and_the_versions_without_the_lasso_did_not_change():
    old, new = load("holdout_swapped_names.json"), load("holdout.json")
    periods = {"2022-2025": 48, "2022-2024": 36}
    assert old["status"].startswith("SUPERSEDED")
    check_record(old, periods)
    assert {old[p][f"vs_{k}"]["verdict"] for p in periods for k in BASES} == {"tie holds"}
    assert [round(old["2022-2025"][f"vs_{k}"]["paired_mean_t"]["lag12"], 2) for k in BASES] == [1.93, 1.85]
    for p in ("1970-2021", *periods):
        for k in BASES:
            before, after = old[p][f"vs_{k}"]["sharpe"], new[p][f"vs_{k}"]["sharpe"]
            assert abs(before[1] - after[1]) < 1e-6 and abs(before[0] - after[0]) > 1e-4


def test_shortcut_check_is_on_record():
    """It corrected the names but kept slopes fitted in the old column order, so only E-LASSO differs from the full rerun."""
    check, new = load("holdout_swapped_names.json")["shortcut_check"], load("holdout.json")
    check_record(check, {"2022-2025": 48, "2022-2024": 36})
    assert [round(check["2022-2025"][f"vs_{k}"]["paired_mean_t"]["lag12"], 2) for k in BASES] == [2.21, 2.06]  # as run, since they can't be recomputed
    for k in BASES:
        assert check["2022-2025"][f"vs_{k}"]["verdict"] == "the LASSO adds" and check["2022-2024"][f"vs_{k}"]["verdict"] == "tie holds"
        assert abs(check["2022-2025"][f"vs_{k}"]["sharpe"][1] - new["2022-2025"][f"vs_{k}"]["sharpe"][1]) < 1e-6


def test_corrected_build_is_on_the_boundary_of_the_rule_in_2022_2025():
    """Against the equal blend t is 2.0008, so which side of 2 it falls on may differ between machines. The test allows either."""
    new, x = load("holdout.json")["2022-2025"], rebuilt().loc["2022":"2025"]
    t = {k: paired_t(x["e_lasso"] - x[k]) for k in BASES}
    assert abs(t["no_lasso_half"] - 2) < 0.01 and 1.85 < t["no_lasso_est"] < 1.98
    for k in BASES:
        b = new[f"vs_{k}"]
        gap, r2 = b["sharpe"][0] - b["sharpe"][1], b["d_r2csos"]
        assert b["months"] == len(x) == 48 and max(abs(sharpe(x[c]) - v) for c, v in zip(("e_lasso", k), b["sharpe"])) < 1e-6
        assert 0.15 < gap < 0.25 and -0.10 < r2["est"] < 0  # so the verdict depends only on whether t reaches 2
        assert verdict(gap, 2.0, r2["est"], r2["t"]) == "the LASSO adds" and verdict(gap, 1.999, r2["est"], r2["t"]) == "tie holds"
        assert max(paired_t(x["e_lasso"] - x[k], lag) for lag in (0, 3, 6)) < 1.9


def test_corrected_build_is_a_tie_without_2025():
    new, x = load("holdout.json")["2022-2024"], rebuilt().loc["2022":"2024"]
    for k in BASES:
        b = new[f"vs_{k}"]
        assert b["months"] == len(x) == 36 and max(abs(sharpe(x[c]) - v) for c, v in zip(("e_lasso", k), b["sharpe"])) < 1e-6
        assert verdict(b["sharpe"][0] - b["sharpe"][1], paired_t(x["e_lasso"] - x[k]), b["d_r2csos"]["est"], b["d_r2csos"]["t"]) == "tie holds"


def test_equation_14_on_the_rebuilt_data():
    new, m = load("holdout.json"), rebuilt()
    for period in ("1970-2021", "2022-2025", "2022-2024"):
        x = m.loc[slice(*period.split("-"))]
        for k in BASES:
            b = new[period][f"eq14_vs_{k}"]
            assert max(abs(sharpe(x[c]) - v) for c, v in zip(("e_lasso_eq14", k), b["sharpe"])) < 1e-6
            ahead = period != "1970-2021"
            assert (b["d_sharpe"]["est"] > 0.4) == ahead and (paired_t(x["e_lasso_eq14"] - x[k]) > 2) == ahead


def test_signal_match_table_has_no_mislabeled_signal():
    x = pd.read_csv(C.RESULTS / "signal_match.csv", index_col="signal")
    assert len(x) == 207 and x.index[x["rank_correlation"].isna()].tolist() == ["IdioRisk"] and x["rank_correlation"].min() > 0
    assert not ((x["closest_other_correlation"] >= 0.95) & (x["closest_other_correlation"] - x["rank_correlation"] >= 0.02)).any()
    assert x.loc["zerotradeAlt1", "release_column"] == "zerotrade1M" and x.loc["zerotradeAlt1", "rank_correlation"] > 0.999


def test_the_diagnostic_run_is_labeled_and_its_gaps_are_smaller_than_in_both_builds():
    diag, old, new = (load(f"holdout{k}.json") for k in ("_diagnostic_run", "_superseded_build", ""))
    assert diag["status"].startswith("DIAGNOSIS ONLY") and "swapped" in diag["signal_names"]
    a, b = (diag["2022-2025"][k] for k in ("vs_no_lasso_half", "vs_no_lasso_est"))
    assert [round(x, 2) for x in (a["sharpe_gap"], a["paired_mean_t_lag12"], b["sharpe_gap"], b["paired_mean_t_lag12"])] == [0.06, 1.27, 0.05, 0.64]
    assert {k: tuple(v.values()) for k, v in diag["infinite_values"].items() if k != "what_this_is"} == {"1960-2021": (38, 1151064, 38), "2015-2021": (15, 19937, 0)}
    for period, months in (("2022-2025", 48), ("2022-2024", 36)):
        for k in ("vs_no_lasso_half", "vs_no_lasso_est"):
            a = diag[period][k]
            assert a["months"] == months
            assert abs(a["sharpe_gap"] - (a["sharpe"][0] - a["sharpe"][1])) < 1e-9 and abs(a["r2csos_gap"] - (a["r2csos"][0] - a["r2csos"][1])) < 1e-9
            assert a["verdict"] == verdict(a["sharpe_gap"], a["paired_mean_t_lag12"], a["r2csos_gap"], a["r2csos_gap_t"]) == "tie holds"
            assert 0 < a["sharpe_gap"] < min(old[period][k]["sharpe_gap"], new[period][k]["d_sharpe"]["est"])


def test_dropping_one_month_often_takes_t_below_2():
    """28 and 35 of 48 cases. A case within 0.02 of the cutoff may fall on either side on another machine."""
    m = rebuilt().loc["2022":"2025"]
    for k, reported in (("no_lasso_half", 28), ("no_lasso_est", 35)):
        t = [paired_t((m["e_lasso"] - m[k]).drop(month)) for month in m.index]
        low, high = (sum(x < cutoff for x in t) for cutoff in (1.98, 2.02))
        assert low <= reported <= high and high - low <= 6


def test_headline_gaps_follow_from_the_saved_monthly_series():
    """Recomputes the Sharpe gaps, intervals and holdout t-statistics from monthly returns, so the inference code is tested too."""
    m, r = pd.read_csv(C.RESULTS / "monthly_series.csv", header=[0, 1], index_col=0), load("comparison.json")["primary"]
    for k in ("no_lasso_half", "no_lasso_est"):
        got, want = compare(m["e_lasso"], m[k]), r[f"vs_{k}"]
        assert got["months"] == 624
        assert np.allclose(got["d_sharpe"]["ci90"], want["d_sharpe"]["ci90"], atol=1e-3)
        assert np.allclose(got["d_sharpe_bootstrap_ci90"], want["d_sharpe_bootstrap_ci90"], atol=1e-3)
    h = pd.read_csv(C.RESULTS / "monthly_series_rebuilt.csv", index_col=0).loc["2022-01-01":]
    assert len(h) == 48
    for k, lag6, lag12 in (("no_lasso_half", 1.77, 2.00), ("no_lasso_est", 1.72, 1.92)):
        for lag, want in ((6, lag6), (12, lag12)):
            est, se = mean_diff(h["e_lasso"] - h[k], lag)
            assert abs(est / se - want) < 0.006
