"""Benchmarks for the General-K simulation :
  MW inference : Moon-Weidner (2017) bias-corrected estimator with the heteroskedasticity-robust
                 sandwich W^{-1} Omega W^{-1}, W = (NT)^{-1} sum Z Z', Omega = (NT)^{-1} sum e_it^2 Z_it Z_it',
                 Z_k = M_Lambda X_k M_F at the IFE solution (same objects as mw2017.correction).
  IV2          : two-step IV with defactored regressors, implementation following Norkute, Sarafidis,
                 Yamagata and Cui (2021, J. Econometrics): instruments = current and one-lag regressors
                 defactored by principal-component estimates of the regressor factors; step 1 IV;
                 step 2 projects out factors estimated from step-1 residuals and re-runs IV with the same
                 instruments; unit-clustered sandwich covariance. Valid only for exogenous regressors
                 (feedback order 0 cells); in feedback cells it is a robustness comparison.
These are independent implementations; neither is a published reference code."""
import numpy as np
import mw2017


def mw_inference(y, z, b_ife, r, M):
    n, t = y.shape; k = z.shape[2]
    center, (W, B1, B2, B3) = mw2017.correction(y, z, b_ife, r, M)
    E = y - z @ b_ife
    U, s, Vt = np.linalg.svd(E, full_matrices=False)
    F = Vt[:r].T; Lm = U[:, :r] * s[:r]
    Q = np.eye(t) - F @ F.T; A = np.eye(n) - U[:, :r] @ U[:, :r].T
    e = E - Lm @ F.T
    Z = np.array([A @ x @ Q for x in z.transpose(2, 0, 1)])          # k x n x t
    Om = np.einsum('aij,bij,ij->ab', Z, Z, e * e) / (n * t)
    Wi = np.linalg.inv(W)
    cov = Wi @ Om @ Wi / (n * t)
    return center, cov


def pc_factors(Ymat, r):
    """Ymat: T x M. Returns T x r orthonormal principal-component factors."""
    return np.linalg.eigh(Ymat @ Ymat.T)[1][:, -r:]


def annihilator(F):
    return np.eye(F.shape[0]) - F @ np.linalg.solve(F.T @ F, F.T)


def iv2(y, z, rx, ry, xfull_lag):
    """y: N x T, z: N x T x (1+K) (lag y, x's). xfull_lag: N x K, the regressors one period before the sample.
    Returns step-2 estimate and its unit-clustered covariance."""
    n, t = y.shape; k = z.shape[2]; K = k - 1
    X = z[:, :, 1:]                                                 # N x T x K
    Xlag = np.concatenate([xfull_lag[:, None, :], X[:, :-1, :]], 1) # N x T x K
    Fx = pc_factors(X.transpose(1, 0, 2).reshape(t, -1), rx)        # factors of x over T
    Fxl = pc_factors(Xlag.transpose(1, 0, 2).reshape(t, -1), rx)    # factors of lagged x
    Mx, Mxl = annihilator(Fx), annihilator(Fxl)
    Zi = np.concatenate([np.einsum('ts,nsk->ntk', Mx, X), np.einsum('ts,nsk->ntk', Mxl, Xlag)], 2)  # N x T x 2K

    def iv(Mproj):
        Zp = np.einsum('ts,nsk->ntk', Mproj, Zi)
        A = np.einsum('ntk,ntj->kj', Zp, z) / n
        Bm = np.einsum('ntk,ntj->kj', Zp, Zi) / n
        c = np.einsum('ntk,nt->k', Zp, y) / n
        Bi = np.linalg.inv(Bm)
        G = A.T @ Bi @ A
        th = np.linalg.solve(G, A.T @ Bi @ c)
        return th, Zp, A, Bi, G
    th1 = iv(np.eye(t))[0]
    u1 = y - z @ th1
    Fy = pc_factors(u1.T, ry)
    My = annihilator(Fy)
    th2, Zp, A, Bi, G = iv(My)
    res = (y - z @ th2) @ My
    g = np.einsum('ntk,nt->nk', Zp, res)
    Om = g.T @ g / n
    Gi = np.linalg.inv(G)
    cov = Gi @ A.T @ Bi @ Om @ Bi @ A @ Gi / n
    return th2, cov
