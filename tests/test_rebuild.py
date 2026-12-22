import numpy as np
import pandas as pd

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
