"""Reproduce Bai (2024, J. Econometrics) Table 2: dynamic panel, r = 2, strictly exogenous x correlated with
loadings, factors and their product; 2T periods simulated, first half discarded; var(eps) = 1 in the first
half and t (t = 1..T) in the retained half; delta_t = 0 but time effects estimated.
  python repro_table2.py REPS"""
import sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import bai2024

BETA = np.array([1.0, 2.0])


def dgp(N, T, alpha, rep):
    rng = np.random.default_rng(1000003 * rep + 1009 * T + N + int(alpha * 10))
    r = 2; TT = 2 * T
    lam = rng.normal(size=(N, r)); f = rng.normal(size=(TT + 1, r))
    xi = rng.normal(size=(N, TT + 1, 2))
    x = (lam.sum(1)[:, None, None] + f.sum(1)[None, :, None] + (lam @ f.T)[:, :, None] + xi)
    sd = np.r_[np.ones(T + 1), np.sqrt(np.arange(1, T + 1))]
    eps = rng.normal(size=(N, TT + 1)) * sd
    y = np.zeros((N, TT + 1))
    for t in range(1, TT + 1):
        y[:, t] = alpha * y[:, t - 1] + x[:, t] @ BETA + lam @ f[t] + eps[:, t]
    return y[:, T + 1:], y[:, T], x[:, T + 1:]


def one(args):
    N, T, alpha, rep = args
    y, y0, x = dgp(N, T, alpha, rep)
    st = time.time(); o = bai2024.fit(y, y0, x, 2)
    return (N, T, alpha, rep, o['alpha'], *o['beta'], o['iters'], o['converged'], time.time() - st)


if __name__ == '__main__':
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    cells = [(N, T, a) for a in (0.5, 1.0) for T in (5, 10) for N in (100, 200, 500)]
    tasks = [(N, T, a, i) for (N, T, a) in cells for i in range(reps)]
    with ProcessPoolExecutor(2) as p:
        res = np.array(list(p.map(one, tasks, chunksize=8)), dtype=float)
    import pandas as pd
    d = pd.DataFrame(res, columns='N T alpha rep a b1 b2 iters conv sec'.split())
    d.to_csv(f'repro_table2_{reps}.csv', index=False)
    s = d.groupby(['alpha', 'T', 'N']).agg(a=('a', 'mean'), a_sd=('a', 'std'), b1=('b1', 'mean'), b1_sd=('b1', 'std'),
                                         b2=('b2', 'mean'), b2_sd=('b2', 'std'), iters=('iters', 'mean'),
                                         conv=('conv', 'mean'), sec=('sec', 'mean'))
    print(s.round(3).to_string())
