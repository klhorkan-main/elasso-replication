import numpy as np
import pandas as pd
import pytest

import build_panel as B


def test_standardize():
    v = pd.Series(np.r_[np.arange(-100.0, 100.0), np.nan, np.inf])
    z = B.standardize(v, True)
    assert abs(z.mean()) < 1e-12 and abs(z.std(ddof=1) - 1) < 1e-12 and z.notna().all()
    assert z.iloc[-1] == z.iloc[-2]  # infinite and missing values both get the mean
    d = B.standardize(pd.Series([0.0, 0, 0, 1, np.nan]), False)
    assert d.iloc[4] == d.iloc[0]  # a 0/1 signal is filled with the median


def test_lower_tail_is_kept_when_every_value_is_positive():
    z = B.standardize(pd.Series(np.r_[0.001, np.linspace(5, 6, 199)]), True)
    assert z.iloc[0] < -5


def test_lags_need_consecutive_months():
    x = pd.DataFrame({"permno": [1, 1, 1, 2], "ym": [201911, 201912, 202002, 202003], "ret": 0.1, "prc": [1.0, 2, 3, 4], "me": [10.0, 20, 30, 40]})
    assert B.lagged(x)["me_lag"].tolist()[1] == 10 and B.lagged(x)["me_lag"].isna().tolist() == [True, False, True, True]


@pytest.fixture
def signals():
    """Three related signals, like the 1-, 6- and 12-month averages of one variable, and an unrelated one."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=2000)
    x = pd.DataFrame({k: base + s * rng.normal(size=2000) for k, s in {"six": 0.3, "one": 0.6, "twelve": 0.4}.items()})
    return x.assign(other=rng.normal(size=2000))


def test_swapped_signals_are_caught(signals):
    ours = signals.rename(columns={"six": "one", "one": "six"})[signals.columns]
    assert B.mislabeled(B.rank_correlations(signals, ours)) == {"six": "one", "one": "six"}


def test_right_names_pass_even_if_a_release_changed_or_dropped_a_signal(signals):
    ours = signals.copy()
    ours["other"] = np.random.default_rng(1).normal(size=2000)  # redefined: matches nothing
    ours["twelve"] = np.nan  # dropped, though "six" is close to it
    theirs = signals.assign(twelve=signals["six"] + 1e-3 * signals["other"])
    assert B.mislabeled(B.rank_correlations(theirs, ours)) == {}


def test_a_signal_that_is_missing_or_has_the_wrong_sign_is_caught(signals):
    assert B.unmatched(B.rank_correlations(signals, signals)) == []
    assert B.unmatched(B.rank_correlations(signals, signals.assign(one=np.nan))) == ["one"]
    assert B.unmatched(B.rank_correlations(signals, signals.assign(other=-signals["other"]))) == ["other"]
    assert B.unmatched(B.rank_correlations(signals, signals.set_index(signals.index + len(signals)))) == list(signals)  # no stock in common
    idio = signals.rename(columns={"other": "IdioRisk"})
    assert B.unmatched(B.rank_correlations(idio, idio.assign(IdioRisk=np.nan))) == []  # the release doesn't have it


def test_zero_trading_names_follow_the_documentation():
    """2022.03 documentation: zerotrade "is the 6-month average", zerotradeAlt1 "1-month", zerotradeAlt12 "12-month"."""
    assert B.ALIAS == {"zerotrade": "zerotrade6M", "zerotradeAlt1": "zerotrade1M", "zerotradeAlt12": "zerotrade12M"}
