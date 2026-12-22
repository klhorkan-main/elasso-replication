import numpy as np
import pandas as pd
import pytest

from conftest import make_frames
from elasso import evaluate as E, factors as F, inference as I
from elasso.panel import panel


def test_r2_is_zero_for_a_constant_and_100_for_the_truth():
    rng = np.random.default_rng(0)
    y, me = rng.standard_normal(200), rng.lognormal(size=200)
    assert E.month_stats(np.full(200, 7.0), y, me)["r2csos"] == pytest.approx(0)
    s = E.month_stats(y + 5, y, me)  # missing the market's level costs nothing
    assert (s["r2csos"], s["delta"], s["r2csmz"]) == pytest.approx((100, 1, 100))
    assert E.month_stats(2 * y, y, me)["delta"] == pytest.approx(0.5)


def test_portfolio_by_hand():
    f, y = np.arange(10.0), np.arange(10.0) * 10
    me, ex = np.r_[1.0, 3.0, np.ones(6), 1.0, 3.0], np.ones(10)
    r = E.month_returns(f, y, me, ex)
    assert (r["short"], r["long"]) == pytest.approx((7.5, 87.5)) and r["ls"] == pytest.approx(80)


def test_breakpoints_come_from_nyse_stocks():
    f, ex = np.arange(20.0), np.r_[np.ones(10), np.full(10, 3)]
    short, long_ = E.legs(f, ex)
    assert short.sum() == 2 and long_.sum() == 12


def test_performance_and_drawdown_by_hand():
    r = np.array([10.0, -50.0, 20.0, 5.0])
    p = E.performance(r)
    assert p["mdd"] == pytest.approx(50) and p["mean"] == pytest.approx(12 * r.mean())
    assert p["sharpe"] == pytest.approx(E.sharpe(r))


def test_hac_standard_error():
    y = np.random.default_rng(1).standard_normal(400).cumsum() * 0.1 + np.random.default_rng(2).standard_normal(400)
    assert E.hac_se(y, 0, False) == pytest.approx(y.std() / np.sqrt(len(y)))
    assert E.hac_se(y, 12, False) == pytest.approx(I.mean_diff(y, 12)[1])
    sm = pytest.importorskip("statsmodels.api")
    fit = sm.OLS(y, np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": 12, "use_correction": False})
    assert E.hac_se(y, 12, False) == pytest.approx(fit.bse[0])


def test_ledoit_wolf_agrees_with_the_iid_formula_on_iid_normal_returns():
    z = np.random.default_rng(1).multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], size=20_000)
    a, b = 0.01 + 0.04 * z[:, 0], 0.008 + 0.04 * z[:, 1]
    (d, se), (d2, se2) = I.sharpe_diff(a, b, lag=0), I.sharpe_diff_iid(a, b)
    assert d == pytest.approx(d2, abs=1e-3) and se == pytest.approx(se2, rel=0.05)


def test_equivalence_is_the_90_percent_interval_rule():
    assert I.tost(0.0, 0.05)["equivalent"] and not I.tost(0.0, 0.07)["equivalent"] and not I.tost(0.05, 0.04)["equivalent"]


def test_a_strategy_is_equivalent_to_itself():
    m = pd.DataFrame({"ls": np.random.default_rng(0).standard_normal(100), "r2csos": 1.0})
    with np.errstate(invalid="ignore"):
        assert I.compare(m, m)["d_sharpe"]["est"] == 0


def test_spanning_regression_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    rng, i = np.random.default_rng(0), pd.date_range("2000-01-01", periods=200, freq="MS")
    x = pd.DataFrame(rng.standard_normal((200, 2)), index=i, columns=["A", "B"])
    y = pd.Series(0.5 + x["A"] + rng.standard_normal(200), index=i)
    a, b, h = F.spanning(y, x), sm.OLS(y, sm.add_constant(x)).fit(), F.spanning(y, x, se_type="hac", lag=6, prewhite=False)
    assert np.allclose(a.coef, b.params) and np.allclose(a.t, b.tvalues) and a.r2 == pytest.approx(b.rsquared)
    assert np.allclose(h.t, sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 6, "use_correction": False}).tvalues)


def test_trading_costs(market):
    market(*make_frames())
    p, rng = panel(), np.random.default_rng(0)
    fixed = {t: p.permno[p.rows(t)] for t in range(1, 12)}  # a constant ranking trades only when stocks enter, leave or drift
    noisy = {t: rng.standard_normal(len(f)) for t, f in fixed.items()}
    a, b = E.trading(fixed), E.trading(noisy)
    assert np.isnan(a["turnover"].iloc[0]) and a["cost"].iloc[0] == 0
    assert a["turnover"].mean() < b["turnover"].mean() <= 2
    assert np.allclose(b["ls"], E.evaluate(noisy)["ls"])


def test_a_partly_missing_forecast_is_an_error(market):
    market(*make_frames())
    p = panel()
    f = np.random.default_rng(0).standard_normal(len(p.permno[p.rows(3)]))
    assert len(E.evaluate({3: f, 4: np.full(len(p.permno[p.rows(4)]), np.nan)})) == 1  # no signal yet, so the month is skipped
    f[0] = np.nan
    with pytest.raises(ValueError, match="1970-04: 1 of"):
        E.evaluate({3: f})
