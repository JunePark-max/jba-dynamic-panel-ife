"""Pooled dynamic common correlated effects (DCCEP) estimators used in the paper.

simulation(): the simulation version, which projects out a constant and the current
and lagged cross-sectional averages supplied by the data-generating process history.
empirical(): the empirical version with `lags` lags of cross-sectional averages of
(y, z) (Chudik and Pesaran, 2015); the first `lags` periods are lost.
"""
import numpy as np


def simulation(y, z, hist, p):
    t = y.shape[1]
    k = z.shape[2]
    D = np.column_stack([np.ones(t)] + [hist[p - i:t + p - i] for i in range(p + 1)])
    Q = np.linalg.svd(D, full_matrices=False)[0][:, :np.linalg.matrix_rank(D)]
    if t - Q.shape[1] < 3:
        return None                                   # insufficient residual degrees of freedom
    w = z - np.einsum('ts,nsk->ntk', Q @ Q.T, z)
    return np.linalg.lstsq(w.reshape(-1, k), (y - y @ Q @ Q.T).ravel(), rcond=None)[0]


def empirical(y, z, lags=4):
    t = y.shape[1]
    a = np.column_stack([y.mean(0), z.mean(0)])
    D = np.column_stack([np.ones(t - lags)] + [a[lags - k:t - k] for k in range(lags + 1)])
    Q = np.linalg.svd(D, full_matrices=False)[0][:, :np.linalg.matrix_rank(D)]
    yy = y[:, lags:]
    zz = z[:, lags:]
    zt = zz - np.einsum('ts,nsk->ntk', Q @ Q.T, zz)
    return np.linalg.lstsq(zt.reshape(-1, z.shape[2]), (yy - yy @ Q @ Q.T).ravel(), rcond=None)[0]
