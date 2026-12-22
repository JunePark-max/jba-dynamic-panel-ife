"""Replicate Bai (2024, J. Econometrics 240, 105636) Table 2 with an independent quasi-FIML implementation.
  python run_table2.py --reps 100 --workers 4      (resumable: finished panels are kept in table2_results.csv)
Estimator: bai2024.fit_multistart (EM starts on an alpha grid + quasi-Newton on the profile likelihood,
analytic gradient; the highest-likelihood solution is reported)."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse, time, csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
import repro_table2 as R, bai2024 as B

P = Path(__file__).resolve().parent
OUT = P / 'table2_results.csv'
COLS = 'N T alpha rep a b1 b2 alpha_spread_starts seconds'.split()
# Bai (2024) Table 2, MLE columns: mean and SD of (alpha, beta1, beta2), 5000 repetitions
PAPER = {(0.5, 5, 100): (0.488, 0.051, 1.050, 0.141, 2.047, 0.142), (0.5, 5, 200): (0.496, 0.037, 1.017, 0.087, 2.016, 0.088),
         (0.5, 5, 500): (0.499, 0.023, 1.004, 0.049, 2.003, 0.050), (0.5, 10, 100): (0.495, 0.033, 1.037, 0.105, 2.034, 0.103),
         (0.5, 10, 200): (0.499, 0.021, 1.007, 0.059, 2.007, 0.059), (0.5, 10, 500): (0.500, 0.012, 1.002, 0.033, 2.001, 0.034),
         (1.0, 5, 100): (0.983, 0.043, 1.051, 0.145, 2.045, 0.148), (1.0, 5, 200): (0.990, 0.032, 1.016, 0.087, 2.012, 0.089),
         (1.0, 5, 500): (0.996, 0.019, 1.005, 0.051, 2.003, 0.053), (1.0, 10, 100): (0.991, 0.022, 1.037, 0.110, 2.032, 0.109),
         (1.0, 10, 200): (0.995, 0.015, 1.007, 0.059, 2.005, 0.059), (1.0, 10, 500): (0.998, 0.008, 1.002, 0.034, 2.001, 0.035)}


def one(task):
    N, T, a, rep = task
    st = time.time(); y, y0, x = R.dgp(N, T, a, rep)
    try:
        o = B.fit_multistart(y, y0, x, 2)
        return [N, T, a, rep, o['alpha'], *o['beta'], o['spread'], time.time() - st]
    except Exception as e:  # recorded as a failure (NaN) instead of stopping the whole run
        print(f'  panel N={N} T={T} alpha={a} rep={rep} failed: {e!r}', flush=True)
        return [N, T, a, rep, np.nan, np.nan, np.nan, np.nan, time.time() - st]


def clean(d):
    """Drop a line cut off when the window was closed (no timing recorded) and keep one row per panel."""
    d = d.dropna(subset=['seconds'])
    return d.drop_duplicates(['N', 'T', 'alpha', 'rep'], keep='last')


def summarize(d):
    rows = []
    for (a, T, N), g in d.groupby(['alpha', 'T', 'N']):
        pa = PAPER[(a, int(T), int(N))]
        failed = int(g.a.isna().sum()); g = g.dropna(subset=['a'])
        rows.append(dict(alpha_true=a, T=int(T), N=int(N), reps=len(g), failed=failed,
                         a_mean=g.a.mean(), a_sd=g.a.std(), paper_a=pa[0], paper_a_sd=pa[1],
                         b1_mean=g.b1.mean(), b1_sd=g.b1.std(), paper_b1=pa[2], paper_b1_sd=pa[3],
                         b2_mean=g.b2.mean(), b2_sd=g.b2.std(), paper_b2=pa[4], paper_b2_sd=pa[5],
                         z_a=(g.a.mean() - pa[0]) / (pa[1] / np.sqrt(len(g))),
                         z_b1=(g.b1.mean() - pa[2]) / (pa[3] / np.sqrt(len(g))),
                         z_b2=(g.b2.mean() - pa[4]) / (pa[5] / np.sqrt(len(g))), sec_per_fit=g.seconds.mean()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=100); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    cells = [(N, T, al) for al in (0.5, 1.0) for T in (5, 10) for N in (100, 200, 500)]
    reps = 2 if a.smoke else a.reps
    out = P / ('table2_smoke.csv' if a.smoke else OUT.name)
    done = set()
    if out.exists() and not a.smoke:
        d0 = clean(pd.read_csv(out, on_bad_lines='skip')); done = set(map(tuple, d0[['N', 'T', 'alpha', 'rep']].astype(float).values))
    elif not out.exists() or a.smoke:
        with open(out, 'w', newline='') as f: csv.writer(f).writerow(COLS)
    tasks = [(N, T, al, i) for (N, T, al) in cells for i in range(reps) if (float(N), float(T), al, float(i)) not in done]
    print(f'{len(tasks)} panels to estimate ({len(done)} already done), {a.workers} workers', flush=True)
    st = time.time()
    with ProcessPoolExecutor(a.workers) as pool, open(out, 'a', newline='') as f:
        w = csv.writer(f)
        futs = [pool.submit(one, t) for t in tasks]
        for k, fu in enumerate(as_completed(futs), 1):
            w.writerow(fu.result()); f.flush()
            if k % 20 == 0 or k == len(tasks):
                el = time.time() - st
                print(f'[{k}/{len(tasks)}] {el/60:.1f} min elapsed, about {el/k*(len(tasks)-k)/60:.0f} min left', flush=True)
    s = summarize(clean(pd.read_csv(out, on_bad_lines='skip')))
    s.to_csv(P / ('table2_summary_smoke.csv' if a.smoke else 'table2_summary.csv'), index=False)
    pd.set_option('display.width', 250)
    print(s[['alpha_true', 'T', 'N', 'reps', 'failed', 'a_mean', 'paper_a', 'b1_mean', 'paper_b1', 'b2_mean', 'paper_b2', 'a_sd', 'paper_a_sd', 'b1_sd', 'paper_b1_sd']].round(3).to_string(index=False))
    print('\nz = (our mean - paper mean) / (paper SD / sqrt(reps)); |z| > 3 in many cells would indicate a mismatch.')


if __name__ == '__main__':
    main()
