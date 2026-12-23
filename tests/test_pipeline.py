"""Timing and construction on a synthetic market. The look-ahead tests change the future and require the past not to move."""
import numpy as np
import pytest

from conftest import T, make_frames
from elasso import pipeline as P, simulate as S
from elasso.estimators import wls
from elasso.panel import panel


def forecasts():
    f, w = P.fit("lasso", n_jobs=1), P.fit("wls", select=False, n_jobs=1)
    return {"e_lasso": P.e_lasso(f), "eq14": P.e_lasso(f, "eq14"), "no_lasso": P.no_lasso(w), "no_lasso_est": P.no_lasso(w, None), "window": P.no_lasso(w, None, 12), "selector": S.selector_forecast(w)}


@pytest.mark.parametrize("cut", [15, 28])
def test_forecasts_ignore_everything_that_happens_later(market, cut):
    """The forecast for month `cut` may use returns through cut-1 and signals in row `cut`, which are known at cut-1."""
    frames, months, names = make_frames()
    market(frames, months, names)
    before = forecasts()
    rng, changed = np.random.default_rng(3), [f.copy() for f in frames]
    for t in range(cut, T):
        changed[t]["ret"] = rng.permutation(changed[t]["ret"].to_numpy()) * 3
        if t > cut:
            changed[t][names] = rng.standard_normal((len(changed[t]), len(names)))
    market(changed, months, names)
    after = forecasts()
    for k in before:
        past = [t for t in before[k] if t <= cut]
        assert past and all(np.array_equal(before[k][t], after[k][t]) for t in past), k
        assert any(not np.array_equal(before[k][t], after[k][t]) for t in before[k] if t > cut), k


def test_forecast_built_by_hand(market):
    """No LASSO, written out from its definition for one month."""
    frames, months, names = make_frames()
    market(frames, months, names)
    f, t = P.fit("wls", select=False, n_jobs=1), 9
    use = names[:7]  # signal 7 isn't available yet
    slopes, single = [], None
    for s in range(t):
        x, y, w = frames[s][use].to_numpy(), 100 * frames[s]["ret"].to_numpy(), frames[s]["me"].to_numpy()
        slopes.append(np.hstack(wls(x, y, w / w.mean())))
        single = [wls(x[:, j], y, w / w.mean()) for j in range(7)]
    z, b = frames[t][use].to_numpy(), np.mean(slopes, axis=0)
    s_part, c_part = b[0] + z @ b[1:], np.mean([a + z[:, j] * s[0] for j, (a, s) in enumerate(single)], axis=0)
    assert np.allclose(P.no_lasso(f)[t], 0.5 * s_part + 0.5 * c_part)


def test_signal_needs_two_complete_months(market):
    market(*make_frames())
    f = P.fit("wls", select=False, n_jobs=1)
    assert np.isnan(f.coef[9, 8]) and not np.isnan(f.coef[10, 8])
    assert not P.mean_selection(f)[10, 7] and P.mean_selection(f)[11, 7]


def test_shift_as_coded():
    assert P.shift_as_coded(np.array([1.0, 2.0, 3.0])).tolist() == [2.0, 3.0, 2.0]


def test_averages_skip_missing_months():
    x = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 8.0]])
    assert np.allclose(P.average(x)[1:], [[2.0, 4.0], [3.0, 6.0]])
    assert np.allclose(P.average(x, 2)[2], [4.0, 6.0])
    assert P.average(x, 1) is x


def test_theta_recovers_a_known_blend_and_is_clipped(market):
    market(*make_frames())
    p, rng = panel(), np.random.default_rng(0)
    y, me, _ = p.stocks(5)
    a, d = rng.standard_normal(len(y)), rng.standard_normal(len(y))
    assert P.encompassing_slope(a, a + d, a + 0.3 * d, me) == pytest.approx(0.3)
    f = P.fit("wls", select=False, n_jobs=1)
    _, theta = P.blend(f, P.s_forecast(f), P.c_forecast(f, P.mean_selection(f)))
    assert theta["theta"].between(0, 1).all()


def test_restricted_universe_uses_only_its_stocks(market):
    market(*make_frames())
    p, f = panel(), P.fit("wls", "top100", select=False, n_jobs=1)
    assert all(len(i) == 100 for i in f.idx.values())
    _, me, _ = p.stocks(3)
    assert me[f.idx[3]].min() >= np.sort(me)[-100]
    assert all(len(v) == 100 for v in P.no_lasso(f).values())


def test_planted_returns_leave_real_returns_alone_when_nothing_changes(market, monkeypatch):
    market(*make_frames())
    p, f = panel(), P.fit("wls", select=False, n_jobs=1)
    monkeypatch.setattr(S.np.random, "default_rng", lambda seed: type("Same", (), {"permutation": staticmethod(np.arange)}))
    assert np.allclose(S.planted_returns(np.nan_to_num(np.nanmean(f.coef[:, 1:], axis=0)), f, 0), p.ret)


def test_a_signal_that_starts_late_gets_no_premium_when_none_is_planted(market):
    """Signal 7 is priced in the real returns and missing for ten months. Its simulated slopes must average zero over donor draws."""
    frames, months, names = make_frames()
    for f in frames[10:]:
        f["ret"] += 0.02 * f["x7"]
    market(frames, months, names)
    w = P.fit("wls", select=False, n_jobs=1)
    assert np.nanmean(w.coef[:, 8]) > 1.5
    draws = [np.nanmean(P.fit("wls", y=S.planted_returns(np.zeros(len(names)), w, seed), select=False, n_jobs=1).coef[:, 1:], axis=0) for seed in range(40)]
    error = np.std(draws, axis=0, ddof=1) / np.sqrt(len(draws))
    assert 0 < error[7] < 0.05 and abs(np.mean(draws, axis=0)[7]) < 3 * error[7]
    assert np.allclose(np.array(draws)[:, :7], 0)


def test_a_slope_missing_in_the_donor_month_leaves_only_the_planted_premium(market, monkeypatch):
    """Donors run backwards, so month 35 draws month 4, before signal 7 starts."""
    market(*make_frames())
    w, beta = P.fit("wls", select=False, n_jobs=1), np.linspace(-1, 1, 8)
    monkeypatch.setattr(S.np.random, "default_rng", lambda seed: type("Backwards", (), {"permutation": staticmethod(lambda n: np.arange(n)[::-1])}))
    slopes = P.fit("wls", y=S.planted_returns(beta, w, 0), select=False, n_jobs=1).coef[35, 1:]
    assert slopes[7] == pytest.approx(beta[7])
    assert np.allclose(slopes[:7], (w.coef[4, 1:] - np.nanmean(w.coef[:, 1:], axis=0) + beta)[:7])
