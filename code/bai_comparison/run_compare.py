"""JBA versus a Bai (2024)-type quasi-FIML on the same General-K panels (T = 10, 20; reps 0..49).
  python run_compare.py --workers 4        (resumable)       python run_compare.py --smoke
Bai-type estimator: bai_struct.fit_ecm = quasi-FIML of the JBA structural system (y equation + auxiliary x equation
with feedback order p, Cov(eps, v) = 0), loadings projected on the first p periods, ECM as in Bai (2024, Sec. 6).
Variants: 'oracle' uses the true feedback order p = lag (favourable to Bai); 'p4' uses p = 4 (nests every order,
no selection; K = 1 only).  Starting value: the JBA estimate of the same panel (a consistent estimator).
JBA, MW and IFE estimates are taken from the archived General-K run (benchmarks_from_E1.csv, same panels)."""
import os
for _k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse, csv, time, itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd
import dgp_k, bai_struct as S

P = Path(__file__).resolve().parent
KEY = ['K', 'rho', 'N', 'T', 'persistence', 'lag', 'rep']
COLS = KEY + ['variant', 'p', 'phi', 'b1', 'b2', 'b3', 'g', 'negll', 'iters', 'converged', 'seconds', 'error']
BENCH = None


def bench():
    global BENCH
    if BENCH is None:
        BENCH = pd.read_csv(P / 'benchmarks_from_E1.csv').set_index(KEY + ['method']).sort_index()
    return BENCH


def one(task):
    K, rho, n, t, phi, lag, rep, variant = task
    p = lag if variant == 'oracle' else 4
    st = time.time()
    try:
        y, z, _, _ = dgp_k.generate(K, n, t, phi, lag, rep, rho)
        j = bench().loc[(K, rho, n, t, phi, lag, rep, 'JBA')]
        th0 = np.r_[j[['phi', 'b1', 'b2', 'b3'][:K + 1]].values.astype(float), np.zeros(K * p)]
        with np.errstate(all='ignore'):
            o = S.fit_ecm(y, z[:, 0, 0], z[:, :, 1:], p, 2 * K, th0, maxit=3000)
        th = o['theta']; b = list(th[1:1 + K]) + [np.nan] * (3 - K)
        return [K, rho, n, t, phi, lag, rep, variant, p, th[0], *b, ' '.join(f'{v:.6f}' for v in th[1 + K:]),
                o['negll'], o['iters'], int(o['converged']), time.time() - st, '']
    except Exception as e:
        return [K, rho, n, t, phi, lag, rep, variant, p] + [np.nan] * 4 + ['', np.nan, 0, 0, time.time() - st, repr(e)[:150]]


def tasks(reps, smoke=False):
    out = []
    for K in (1, 2, 3):
        for rho, n, t, phi, lag in itertools.product((0.0, 0.5), (100, 300), (10, 20), (0.5, 0.8), (0, 2)):
            if K == 1 and rho > 0:
                continue
            for v in (('oracle', 'p4') if K == 1 else ('oracle',)):
                for rep in range(reps):
                    out.append((K, rho, n, t, phi, lag, rep, v))
    if smoke:
        keep = {(1, 0.0, 100, 10, 0.5, 2), (2, 0.5, 300, 20, 0.8, 0), (3, 0.5, 100, 10, 0.5, 2), (1, 0.0, 300, 20, 0.8, 2)}
        out = [x for x in out if x[:6] in keep and x[6] < 2 and x[7] == 'oracle']
    return out


def clean(d):
    d = d.dropna(subset=['seconds'])
    return d.drop_duplicates(KEY + ['variant'], keep='last')


def summarize(d):
    b = pd.read_csv(P / 'benchmarks_from_E1.csv')
    rows = []
    true_b = dict(b1=0.7, b2=0.5, b3=-0.3)
    for (K, rho, n, t, ph, lag, v), g in d.groupby(['K', 'rho', 'N', 'T', 'persistence', 'lag', 'variant']):
        ok = g[g.error.fillna('') == '']
        r = dict(K=K, rho=rho, N=n, T=t, persistence=ph, lag=lag, variant=v, panels=len(g), failed=len(g) - len(ok),
                 converged=ok.converged.mean(), sec=ok.seconds.mean())
        m = ok.merge(b, on=KEY, suffixes=('', '_b'))
        for meth in ('Bai', 'JBA', 'MW', 'IFE'):
            s = m if meth == 'Bai' else m[m.method == meth]
            suf = '' if meth == 'Bai' else '_b'
            if meth == 'Bai':
                s = s.drop_duplicates(KEY)
            for c in ['phi'] + [f'b{k}' for k in range(1, K + 1)]:
                e = s[c + suf] - (s.persistence if c == 'phi' else true_b[c])
                r[f'{meth}_{c}_bias'] = e.mean(); r[f'{meth}_{c}_rmse'] = np.sqrt((e ** 2).mean())
        for c in ['phi'] + [f'b{k}' for k in range(1, K + 1)]:
            r[f'JBA_over_Bai_{c}_rmse'] = r[f'JBA_{c}_rmse'] / r[f'Bai_{c}_rmse']
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--reps', type=int, default=50); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--smoke', action='store_true'); a = ap.parse_args()
    out = P / ('compare_smoke.csv' if a.smoke else 'compare_results.csv')
    todo = tasks(2 if a.smoke else a.reps, a.smoke)
    done = set()
    if out.exists() and not a.smoke:
        d0 = clean(pd.read_csv(out, on_bad_lines='skip'))
        done = set(tuple(r) for r in d0[KEY + ['variant']].itertuples(index=False, name=None))
    else:
        with open(out, 'w', newline='') as f:
            csv.writer(f).writerow(COLS)
    todo = [x for x in todo if x not in done]
    # heaviest first so that the last minutes are not spent on one slow panel
    todo.sort(key=lambda x: (-x[0], x[3]))
    print(f'{len(todo)} fits to run ({len(done)} already done), {a.workers} workers', flush=True)
    st = time.time()
    with ProcessPoolExecutor(a.workers) as pool, open(out, 'a', newline='') as f:
        w = csv.writer(f); futs = [pool.submit(one, x) for x in todo]
        for k, fu in enumerate(as_completed(futs), 1):
            row = fu.result(); w.writerow(row); f.flush()
            if row[-1]:
                print(f'  failed: {row[:8]} {row[-1]}', flush=True)
            if k % 25 == 0 or k == len(todo):
                el = time.time() - st
                print(f'[{k}/{len(todo)}] {el/60:.0f} min elapsed, about {el/k*(len(todo)-k)/60:.0f} min left', flush=True)
    d = clean(pd.read_csv(out, on_bad_lines='skip'))
    if a.smoke:
        ref = pd.read_csv(P / 'reference_smoke.csv')
        m = d.merge(ref, on=KEY + ['variant'], suffixes=('', '_ref'))
        diff = np.nanmax(np.abs(m[['phi', 'b1', 'b2', 'b3']].values - m[['phi_ref', 'b1_ref', 'b2_ref', 'b3_ref']].values))
        print(f'smoke: {len(m)}/{len(ref)} fits matched, max |diff| vs archived reference = {diff:.2e}  ->',
              'PASS' if len(m) == len(ref) and diff < 1e-4 else 'CHECK')
        return
    s = summarize(d); s.to_csv(P / 'compare_summary.csv', index=False)
    pd.set_option('display.width', 250)
    cols = ['K', 'rho', 'N', 'T', 'persistence', 'lag', 'variant', 'panels', 'failed', 'converged', 'Bai_phi_rmse', 'JBA_phi_rmse', 'MW_phi_rmse',
            'Bai_b1_rmse', 'JBA_b1_rmse', 'JBA_over_Bai_phi_rmse', 'JBA_over_Bai_b1_rmse']
    print(s[cols].round(4).to_string(index=False))
    print('\nFinished. Results: compare_results.csv and compare_summary.csv.')


if __name__ == '__main__':
    main()
