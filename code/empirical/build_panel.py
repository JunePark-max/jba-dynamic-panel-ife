"""Build the estimation arrays of the empirical application.

Input : data/panel.csv (frozen monthly PPI and selling-price expectations, 355 units)
        data/survey_subsectors.csv (production expectations Q5 and order books Q2;
        rebuilt from the EC archive by code/empirical/get_survey.py)
Output: data/emp_arrays.npz with y (N x 67), the lagged outcome and the regressors
        x_j = lagged expanding-window AR(1) prediction errors of survey balance j.

Variable order (fixed before estimation; see data/PREREGISTRATION.txt):
price expectations, production expectations, order books.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
NAMES = ['price_exp', 'production_exp', 'order_books']


def innovation(S):
    """Expanding-window pooled AR(1) prediction error of quarterly balances (divided by ten)."""
    X = S.reshape(len(S), 84, 3).mean(2) / 10
    e = np.full_like(X, np.nan)
    for s in range(12, 84):
        lhs = X[:, 1:s]; rhs = X[:, :s - 1]
        l = lhs - lhs.mean(1, keepdims=True); r = rhs - rhs.mean(1, keepdims=True)
        rho = np.sum(l * r) / np.sum(r * r)
        e[:, s] = X[:, s] - (lhs.mean(1) - rho * rhs.mean(1)) - rho * X[:, s - 1]
    return e


def build():
    p = pd.read_csv(DATA / 'panel.csv')
    P = p.pivot(index=['country', 'industry'], columns='month', values='ppi')
    S1 = p.pivot(index=['country', 'industry'], columns='month', values='price_expectations')
    assert P.shape == (355, 252)
    sv = pd.read_csv(DATA / 'survey_subsectors.csv')
    sv = sv[sv.month.isin(P.columns)]
    S5 = sv.pivot_table(index=['country', 'industry'], columns='month', values='q5').reindex(index=P.index, columns=P.columns)
    S2 = sv.pivot_table(index=['country', 'industry'], columns='month', values='q2').reindex(index=P.index, columns=P.columns)
    common = np.isfinite(S5.values).all(1) & np.isfinite(S2.values).all(1)
    g = 100 * np.diff(np.log(P.values.reshape(355, 84, 3).mean(2)), axis=1)
    E = [innovation(M.values[common]) for M in (S1, S5, S2)]
    arrays = dict(y=g[common, 16:], lag=g[common, 15:-1],
                  X=np.stack([e[:, 16:-1] for e in E], -1), Xlag=np.stack([e[:, 15] for e in E], -1),
                  units=np.array([f'{c}-{i}' for c, i in P.index[common]]))
    assert arrays['y'].shape[1] == 67 and np.isfinite(arrays['X']).all()
    np.savez(DATA / 'emp_arrays.npz', **arrays)
    print(f'N={common.sum()}, T=67, regressors {NAMES}; wrote data/emp_arrays.npz')


if __name__ == '__main__':
    build()
