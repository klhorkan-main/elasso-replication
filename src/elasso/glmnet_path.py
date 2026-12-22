"""glmnet 4.1-10's Gaussian "covariance" coordinate descent, translated to Python.

Derived from the C++ sources of the R package glmnet (Friedman, Hastie, Tibshirani, Simon, Narasimhan, Qian and
Yang), which is licensed under GPL-2. This repository is GPL-2 for that reason; see LICENSE.

Why not a generic LASSO solver: AICc has near-ties along the penalty path, so the penalty that gets selected depends
on where glmnet stops iterating, not only on the exact LASSO solution. This version follows the package's passes,
stopping rules and internal scaling. In covariance mode glmnet 4.1-10 does no strong-rule screening, so neither does
this. Floating-point rounding can't be identical to Eigen's, so results aren't guaranteed to be bit-identical.

Source files followed: point_base.hpp, point_gaussian_base.hpp, point_gaussian_cov.hpp (passes and updates),
internal_base.hpp, internal_gaussian_base.hpp (coefficient, gradient and R2 updates), path_base.hpp,
path_gaussian_base.hpp (penalty sequence, stopping rule), standardize.hpp (scaling).
"""
from __future__ import annotations

import numpy as np
from numba import njit

# glmnet.control() defaults and glmnet() arguments
THRESH = 1e-7
FDEV = 1e-5
DEVMAX = 0.999
MNLAM = 5
NLAMBDA = 100
LAMBDA_MIN_RATIO = 1e-4
EPS = 1e-6
BIG = 9.9e35
MAXIT = 100_000


@njit(cache=True)
def _path(C, g0, xv, ju, a_min, nlam, flmin, thr, sml, rsqmax, mnl, maxit, big):
    """Inputs are glmnet's internal scale: C = x'Wx, g0 = x'Wy, with y at unit weighted variance."""
    p = len(g0)
    g = g0.copy()
    a = np.zeros(p)
    da = np.zeros(p)
    coefs = np.zeros((p, nlam))
    lams = np.zeros(nlam)
    rsqs = np.zeros(nlam)
    active = np.zeros(p, dtype=np.bool_)
    ia = np.zeros(p, dtype=np.int64)
    nin = 0
    rsq = 0.0
    nlp = 0
    warm = False
    alf = max(EPS, flmin) ** (1.0 / (nlam - 1.0))
    alm = 0.0
    lmu = 0

    for m in range(nlam):
        # path_base.hpp, initialize_point
        if m > 1:
            alm *= alf
        elif m == 0:
            alm = big
        else:
            alm0 = 0.0
            for j in range(p):
                if ju[j]:
                    alm0 = max(alm0, abs(g[j]))
            alm = alm0 * alf

        rsq_prev = rsq
        start_partial = warm  # point_gaussian_base.hpp, fit: warm paths start on the active set

        while True:
            if not start_partial:
                # Full pass over every non-excluded signal, in index order
                nlp += 1
                dlx = 0.0
                for k in range(p):
                    if not ju[k]:
                        continue
                    old = a[k]
                    u = g[k] + old * xv[k]
                    v = abs(u) - alm
                    new = 0.0
                    if v > 0.0:
                        new = max(a_min, min(big, (v if u >= 0 else -v) / xv[k]))
                    a[k] = new
                    if old == new:
                        continue
                    if not active[k]:
                        active[k] = True
                        ia[nin] = k
                        nin += 1
                    d = new - old
                    dlx = max(xv[k] * d * d, dlx)
                    rsq += d * (2.0 * g[k] - d * xv[k])
                    for j in range(p):
                        if ju[j]:
                            g[j] -= C[j, k] * d
                if dlx < thr:
                    break
                if nlp > maxit:
                    raise RuntimeError("glmnet path: maximum passes reached")
            start_partial = False

            # Partial fit on the active set (point_gaussian_cov.hpp, partial_fit)
            for l in range(nin):
                da[l] = a[ia[l]]
            warm = True
            while True:
                nlp += 1
                dlx = 0.0
                for l in range(nin):
                    k = ia[l]
                    old = a[k]
                    u = g[k] + old * xv[k]
                    v = abs(u) - alm
                    new = 0.0
                    if v > 0.0:
                        new = max(a_min, min(big, (v if u >= 0 else -v) / xv[k]))
                    a[k] = new
                    if old == new:
                        continue
                    d = new - old
                    dlx = max(xv[k] * d * d, dlx)
                    rsq += d * (2.0 * g[k] - d * xv[k])
                    for q in range(nin):
                        j = ia[q]
                        g[j] -= C[j, k] * d
                if dlx < thr:
                    break
                if nlp > maxit:
                    raise RuntimeError("glmnet path: maximum passes reached")
            for l in range(nin):
                da[l] -= a[ia[l]]
            for j in range(p):
                if active[j] or not ju[j]:
                    continue
                s = 0.0
                for l in range(nin):
                    s += da[l] * C[j, ia[l]]
                g[j] += s

        coefs[:, m] = a
        lams[m] = alm
        rsqs[m] = rsq
        lmu = m + 1
        # path_base.hpp, process_point_fit; path_gaussian_base.hpp for the deviance change
        if lmu < mnl:
            continue
        change = np.inf if rsq == 0 else (rsq - rsq_prev) / rsq
        if change < sml or rsq > rsqmax:
            break
    return coefs[:, :lmu], lams[:lmu], rsqs[:lmu], nlp


def glmnet_path(x: np.ndarray, y: np.ndarray, w: np.ndarray, positive: bool = False, thresh: float = THRESH):
    """Run the path on raw inputs. Returns intercepts, coefficients, lambdas in original units, and R^2."""
    v = w / w.sum()
    ju = x.max(axis=0) > x.min(axis=0)  # glmnet's chkvars: constant columns are excluded
    xm = v @ x
    ym = float(v @ y)
    root = np.sqrt(v)
    Xw = (x - xm) * root[:, None]
    yc = (y - ym) * root
    ys = float(np.sqrt(yc @ yc))
    Yw = yc / ys
    C = Xw.T @ Xw
    g0 = Xw.T @ Yw
    g0[~ju] = 0.0
    xv = np.diag(C).copy()
    a_min = 0.0 if positive else -BIG
    # glmnet()'s R wrapper sets fdev = 0 when any bound is zero, so the constrained path can't stop on deviance change
    sml = 0.0 if positive else FDEV
    # glmnet(): lambda.min.ratio = ifelse(nobs < nvars, 0.01, 1e-04); this matters only with fewer stocks than signals
    flmin = 0.01 if x.shape[0] < x.shape[1] else LAMBDA_MIN_RATIO
    coefs, lams, rsq, _ = _path(C, g0, xv, ju, a_min, NLAMBDA, flmin, thresh, sml, DEVMAX, MNLAM, MAXIT, BIG)
    coefs = coefs * ys
    lams = lams * ys
    if len(lams) >= 3:  # glmnet's fix.lam: the first lambda is extrapolated for reporting
        lams[0] = np.exp(2 * np.log(lams[1]) - np.log(lams[2]))
    return ym - xm @ coefs, coefs, lams, rsq
