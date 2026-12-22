"""The solver against exact answers, and the tuning rules."""
import numpy as np
import pytest

from elasso.estimators import aicc, effective_n, lasso, ridge, scale_weights, wls, wls_univariate
from elasso.glmnet_path import glmnet_path


@pytest.fixture
def month():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1500, 20))
    y = 0.3 + x[:, :3] @ np.array([1.0, -0.5, 0.25]) + rng.standard_normal(1500)
    return x, y, scale_weights(rng.lognormal(sigma=1.0, size=1500))


def test_path_matches_an_exact_solver(month):
    lasso_path = pytest.importorskip("sklearn.linear_model").lasso_path
    x, y, w = month
    _, coef, lams, _ = glmnet_path(x, y, w, thresh=1e-14)
    root = np.sqrt(w)[:, None]
    a, c, _ = lasso_path((x - (w[:, None] * x).mean(0)) * root, (y - (w * y).mean()) * root[:, 0], alphas=lams[1:30], tol=1e-12, max_iter=200_000)
    assert np.abs(coef[:, 1:30] - c[:, np.argsort(-a)]).max() < 1e-5


@pytest.mark.parametrize("positive", [False, True])
def test_solution_satisfies_the_optimality_conditions(month, positive):
    x, y, w = month
    ic, coef, lams, _ = glmnet_path(x, y, w, thresh=1e-14, positive=positive)
    b = coef[:, 25]
    grad = x.T @ (w * (y - ic[25] - x @ b)) / len(y)
    on = b != 0
    assert np.abs(grad[on] - lams[25] * np.sign(b[on])).max() < 1e-5
    assert ((grad if positive else np.abs(grad))[~on] <= lams[25] + 1e-5).all()
    assert not positive or (b >= 0).all()


def test_weights_act_like_repeated_rows():
    rng = np.random.default_rng(5)
    x, w = rng.standard_normal((300, 5)), rng.integers(1, 4, 300)
    y = x[:, 0] + rng.standard_normal(300)
    a, b = glmnet_path(x, y, w.astype(float), thresh=1e-14)[1], glmnet_path(np.repeat(x, w, 0), np.repeat(y, w), np.ones(w.sum()), thresh=1e-14)[1]
    k = min(a.shape[1], b.shape[1])
    assert np.abs(a[:, :k] - b[:, :k]).max() < 1e-8
    assert np.allclose(wls(x, y, w)[1], wls(np.repeat(x, w, 0), np.repeat(y, w), np.ones(w.sum()))[1])


def test_aicc_by_hand():
    assert aicc(np.array([1.0, -1.0, 2.0, -2.0]), np.ones(4), 1) == pytest.approx(4 * np.log(2.5) + 2 * 1 * 4 / 3)
    assert aicc(np.ones(4), np.ones(4), 4) == np.inf


def test_lasso_keeps_the_true_signals_and_picks_the_lowest_aicc(month):
    x, y, w = month
    a, b = lasso(x, y, w)
    assert (b[:3] != 0).all() and np.abs(b[:3] - [1.0, -0.5, 0.25]).max() < 0.1
    ic, coef, *_ = glmnet_path(x, y, w)
    scores = [aicc(y - ic[k] - x @ coef[:, k], w, np.count_nonzero(coef[:, k])) for k in range(coef.shape[1])]
    assert np.allclose(b, coef[:, int(np.argmin(scores))], rtol=1e-9)


def test_scaling_the_weights_changes_nothing(month):
    x, y, w = month
    for fit in (lasso, ridge):
        assert np.allclose(fit(x, y, w)[1], fit(x, y, 37.5 * w)[1], atol=1e-9)


@pytest.mark.parametrize("rule", ["cv5", "cv5_ew", "cv5_group"])
def test_cross_validation_is_repeatable(month, rule):
    x, y, w = month
    g = np.random.default_rng(9).integers(0, 40, len(y))
    assert np.array_equal(lasso(x, y, w, rule, seed=7, groups=g)[1], lasso(x, y, w, rule, seed=7, groups=g)[1])


def test_effective_sample_size_makes_the_fit_sparser(month):
    x, y, w = month
    assert effective_n(np.ones(50)) == pytest.approx(50)
    assert (lasso(x, y, w**2, "aicc_neff")[1] != 0).sum() <= (lasso(x, y, w**2)[1] != 0).sum()


def test_univariate_slopes_match_one_at_a_time_regressions(month):
    x, y, w = month
    x = np.column_stack([x[:, :4], np.ones(len(y))])
    ic, sl = wls_univariate(x, y, w)
    for j in range(4):
        a, b = wls(x[:, j], y, w)
        assert (ic[j], sl[j]) == pytest.approx((a, b[0]))
    assert np.isnan(sl[4])  # a constant column has no slope
