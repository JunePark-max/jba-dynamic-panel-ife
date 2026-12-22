"""DGP for the K-regressor experiment. With K=1 it equals simulation/main/run_mc.py (raw scale)."""
import numpy as np

BETA = [0.7, 0.5, -0.3]
GAMMA = [[.7, -.5], [.5, .3], [0., 0.]]   # regressor 3 is strictly exogenous
PHIS = [.3, .5, .8, .95]


def seed(n, t, phi, lag, rep):
    return 20261202 + 1000000 * PHIS.index(phi) + 10000 * lag + 100 * t + rep


def generate(K, n, t, phi, lag, rep, rho=0.0, r=2):
    """rho: equicorrelation of the auxiliary disturbances v_1..v_K (unit variances)."""
    rng = np.random.default_rng(seed(n, t, phi, lag, rep))
    T = t + 100
    f = rng.normal(size=(T, r)); L = rng.normal(size=(n, r)); u = rng.normal(size=(n, T))
    for k in range(1, T):
        f[k] = .8 * f[k - 1] + .6 * f[k]
    g = L @ f.T
    common = [.4 * g]
    noise = [rng.normal(size=g.shape)]
    for j in range(1, K):                       # extra draws come after the legacy draws
        Lj = rng.normal(size=(n, r))
        common.append(.4 * (Lj @ f.T))
        noise.append(rng.normal(size=(n, T)))
    if rho != 0.0 and K > 1:
        Lc = np.linalg.cholesky((1 - rho) * np.eye(K) + rho * np.ones((K, K)))
        e = np.stack(noise, -1) @ Lc.T
        noise = [e[:, :, j] for j in range(K)]
    xs = [c + v for c, v in zip(common, noise)]
    for j in range(K):
        for k, v in enumerate(GAMMA[j][:lag], 1):
            if v:
                xs[j][:, k:] += v * u[:, :-k]
    y = np.zeros_like(g)
    for k in range(1, T):
        s = phi * y[:, k - 1] + BETA[0] * xs[0][:, k]
        for j in range(1, K):
            s = s + BETA[j] * xs[j][:, k]
        y[:, k] = s + g[:, k] + u[:, k]
    p = int(t ** (1 / 3))
    hist = np.column_stack([y[:, -t - p:].mean(0), y[:, -t - p - 1:-1].mean(0)] + [x[:, -t - p:].mean(0) for x in xs])
    z = np.stack([y[:, -t - 1:-1]] + [x[:, -t:] for x in xs], -1)
    return y[:, -t:], z, hist, p
