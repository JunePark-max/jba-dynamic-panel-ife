"""Interactive fixed effects (IFE) estimator of Bai (2009).

Concentrated least squares: for a candidate slope b, remove the leading r principal
components of the residual matrix and minimize the remaining sum of squares.
Three starting values (pooled OLS, zeros, a persistence-type start) are tried and
the best minimum is kept.

  y : N x T outcome
  z : N x T x k regressors (first column the lagged outcome)
  r : number of factors
Returns (b, H) where H is the T x r estimated factor basis at b.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize


def fit(y, z, r):
    n, t = y.shape
    k = z.shape[2]

    def fun(b):
        e = y - z @ b
        h = eigh(e.T @ e, subset_by_index=[t - r, t - 1])[1]
        res = e - (e @ h) @ h.T
        return np.sum(res * res) / (n * t), -2 * np.einsum('ntk,nt->k', z, res) / (n * t)

    ols = np.linalg.lstsq(z.reshape(-1, k), y.ravel(), rcond=None)[0]
    starts = [ols, np.zeros(k), np.r_[.8, np.full(k - 1, .5)]]
    fits = [minimize(fun, b, jac=True, method='BFGS', tol=1e-9) for b in starts]
    b = min(fits, key=lambda a: a.fun).x
    e = y - z @ b
    h = eigh(e.T @ e, subset_by_index=[t - r, t - 1])[1]
    return b, h
