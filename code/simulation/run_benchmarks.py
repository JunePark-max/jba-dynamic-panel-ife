"""Re-run the benchmark estimators of the Monte Carlo study on the paper's DGP.

Estimators: IFE (Bai 2009), MW (Moon and Weidner 2017 bias correction and sandwich
inference), DCCEP, agLasso and post-agLasso (partial Lu-Su implementation), and IV2
(implementation following Norkute et al. 2021). The JBA estimator itself is not
included in this repository; its archived results are in results/simulation/raw/.

  python code/simulation/run_benchmarks.py --check          re-estimate a few archived panels and compare
  python code/simulation/run_benchmarks.py --K 2 --rho 0.5 --N 100 --T 20 --phi 0.8 --lag 2 --reps 10

Panels are generated with the same seeds as the paper, so the output rows match the
corresponding benchmark rows of the archived raw results.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'code' / 'dgp'), str(ROOT / 'code' / 'benchmarks')]
import dgp_k, dgp_k_ext, ife, dccep, aglasso_lusu, iv2_nsyc  # noqa: E402
from mw2017 import correction  # noqa: E402

BAND = {10: 3, 20: 4, 50: 5, 100: 6}
RAW = ROOT / 'results' / 'simulation' / 'raw'


def point_estimates(K, rho, n, t, phi, lag, rep):
    """IFE, MW, DCCEP, agLasso, post-agLasso point estimates for one panel."""
    y, z, hist, p = dgp_k.generate(K, n, t, phi, lag, rep, rho)
    k = K + 1
    out = {}
    b = ife.fit(y, z, 2)[0]
    out['IFE'] = b
    out['MW'] = correction(y, z, b, 2, BAND[t])[0]
    d = dccep.simulation(y, z, hist, p)
    if d is not None:
        out['DCCEP'] = d
    b8 = ife.fit(y, z, 8)[0]
    best, _ = aglasso_lusu.select(y, z, correction(y, z, b8, 8, min(5, t - 1))[0])
    s = int(best[1])
    out['agLasso'] = best[2:]
    out['post-agLasso'] = (correction(y, z, ife.fit(y, z, s)[0], s, min(5, t - 1))[0] if s
                           else np.linalg.lstsq(z.reshape(-1, k), y.ravel(), rcond=None)[0])
    return out


def inference(K, rho, n, t, phi, lag, rep):
    """MW and IV2 estimates with standard errors for one panel."""
    y, z, hist, p, xlag = dgp_k_ext.generate_with_xlag(K, n, t, phi, lag, rep, rho)
    b = ife.fit(y, z, 2)[0]
    res = {}
    for name, fun in [('MW', lambda: iv2_nsyc.mw_inference(y, z, b, 2, BAND[t])),
                      ('IV2', lambda: iv2_nsyc.iv2(y, z, 2, 2, xlag))]:
        est, cov = fun()
        res[name] = (np.asarray(est), np.sqrt(np.diag(cov)))
    return res


def check():
    k = pd.read_csv(RAW / 'results_k.csv')
    l = pd.read_csv(RAW / 'results_lusu.csv')
    x = pd.read_csv(RAW / 'results_extra.csv')
    cases = [(1, 0.0, 100, 10, 0.5, 0, 0), (2, 0.5, 100, 20, 0.8, 2, 3), (3, 0.5, 300, 50, 0.5, 2, 1)]
    worst = 0.0
    cols = ['phi', 'b1', 'b2', 'b3']
    for c in cases:
        K = c[0]
        key = dict(zip(['K', 'rho', 'N', 'T', 'persistence', 'lag', 'rep'], c))
        new = point_estimates(*c)
        arch = pd.concat([k, l]).loc[lambda d: np.logical_and.reduce([d[a] == v for a, v in key.items()])]
        for m, v in new.items():
            a = arch[arch.method == m][cols[:K + 1]].values[0]
            worst = max(worst, np.abs(a - v).max())
        inf = inference(*c)
        ax = x.loc[np.logical_and.reduce([x[a] == v for a, v in key.items()])]
        for m, (est, se) in inf.items():
            r = ax[ax.method == m].iloc[0]
            worst = max(worst, np.abs(np.array([r[f'est{j}'] for j in range(K + 1)]) - est).max(),
                        np.abs(np.array([r[f'se{j}'] for j in range(K + 1)]) - se).max())
        print('checked', key)
    print(f'maximum absolute difference from archived results: {worst:.2e}')
    print('PASS' if worst < 1e-6 else 'DIFFERENCE ABOVE 1e-6 (check numerical library versions)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--K', type=int, default=1)
    ap.add_argument('--rho', type=float, default=0.0)
    ap.add_argument('--N', type=int, default=100)
    ap.add_argument('--T', type=int, default=20)
    ap.add_argument('--phi', type=float, default=0.5)
    ap.add_argument('--lag', type=int, default=0)
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--out', default='benchmark_results.csv')
    a = ap.parse_args()
    if a.check:
        return check()
    rows = []
    for rep in range(a.reps):
        for m, v in point_estimates(a.K, a.rho, a.N, a.T, a.phi, a.lag, rep).items():
            rows.append(dict(K=a.K, rho=a.rho, N=a.N, T=a.T, persistence=a.phi, lag=a.lag, rep=rep, method=m,
                             **{n: float(e) for n, e in zip(['phi', 'b1', 'b2', 'b3'], v)}))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f'wrote {a.out} ({len(rows)} rows)')


if __name__ == '__main__':
    main()
