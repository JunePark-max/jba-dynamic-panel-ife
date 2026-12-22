"""Benchmark estimates for the empirical application (IFE, MW, DCCEP, IV2, agLasso).

  python code/empirical/get_survey.py               (once; needs the EC archive in data_raw/)
  python code/empirical/build_panel.py
  python code/empirical/run_benchmarks_empirical.py

Reproduces the IC2 rank selection and the benchmark rows of Table 7 of the paper at
the selected rank r = 8 for K = 1, 2, 3, and compares them with the archived results
in results/empirical/estimates.csv. JBA estimates are taken from the archived file
(the JBA code is not included in this repository).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'code' / 'benchmarks'))
import ife, dccep, mw2017, iv2_nsyc, aglasso_lusu  # noqa: E402

MW_BANDWIDTH = 5
NAMES = ['phi', 'beta_price_exp', 'beta_production_exp', 'beta_order_books']


def load(K):
    a = np.load(ROOT / 'data' / 'emp_arrays.npz')
    z = np.concatenate([a['lag'][:, :, None], a['X'][:, :, :K]], 2)
    return a['y'], z, a['Xlag'][:, :K]


def ic2(y, z):
    n, t = y.shape
    out = {}
    for r in range(1, 13):
        b, _ = ife.fit(y, z, r)
        s = np.linalg.svd(y - z @ b, compute_uv=False)
        out[r] = np.log(np.sum(s[r:] ** 2) / (n * t)) + r * (n + t) / (n * t) * np.log(min(n, t))
    return min(out, key=out.get)


def ic2_regressors(X):
    n, t, K = X.shape
    M = X.transpose(1, 0, 2).reshape(t, -1)
    ev = np.sort(np.linalg.eigvalsh(M @ M.T))[::-1]
    c = n * K
    ic = {r: np.log(ev[r:].sum() / (c * t)) + r * (c + t) / (c * t) * np.log(min(c, t)) for r in range(1, 13)}
    return min(ic, key=ic.get)


def main():
    arch = pd.read_csv(ROOT / 'results' / 'empirical' / 'estimates.csv')
    arch = arch[(arch['sample'] == 'common') & (arch.r == 8)]
    rows, worst = [], 0.0
    for K in (1, 2, 3):
        y, z, xlag = load(K)
        r = ic2(y, z)
        print(f'K={K}: IC2 selects r={r}')
        b, _ = ife.fit(y, z, r)
        mw, cov = iv2_nsyc.mw_inference(y, z, b, r, MW_BANDWIDTH)
        est = {'IFE': (b, cov), 'MW': (mw, cov), 'DCCEP': (dccep.empirical(y, z), None)}
        b_iv, cv = iv2_nsyc.iv2(y, z, ic2_regressors(z[:, :, 1:]), r, xlag)
        est['IV2'] = (b_iv, cv)
        b8, _ = ife.fit(y, z, 8)
        best, _ = aglasso_lusu.select(y, z, mw2017.correction(y, z, b8, 8, MW_BANDWIDTH)[0])
        rr = int(best[1])
        est['agLasso'] = (np.array(best[2:]), None)
        est['post-agLasso'] = (mw2017.correction(y, z, ife.fit(y, z, rr)[0], rr, MW_BANDWIDTH)[0] if rr else
                               np.linalg.lstsq(z.reshape(-1, K + 1), y.ravel(), rcond=None)[0], None)
        for m, (v, c) in est.items():
            row = dict(K=K, r=r, method=m)
            for j in range(K + 1):
                row[NAMES[j]] = float(v[j])
                if c is not None:
                    row[NAMES[j] + '_se'] = float(np.sqrt(c[j, j]))
            rows.append(row)
            a = arch[(arch.K == K) & (arch.method == m)]
            if len(a):
                worst = max(worst, max(abs(a[NAMES[j]].values[0] - v[j]) for j in range(K + 1)))
    out = ROOT / 'results' / 'empirical' / 'benchmarks_rerun.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'wrote {out.relative_to(ROOT)}')
    print(f'maximum absolute difference from archived estimates: {worst:.2e}')


if __name__ == '__main__':
    main()
