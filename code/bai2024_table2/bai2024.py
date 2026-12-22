"""Quasi-FIML of Bai (2024, J. Econometrics 240, 105636), Section 2.3: likelihood conditional on y_i0,
strictly exogenous regressors, Mundlak-Chamberlain projection of the loadings on (y_i0, full x path).

Model (t = 1..T):  B y_i = alpha y_i0 e1 + x_i beta + F phi0 y_i0 + F phi w_i + delta + F eta_i + eps_i
                   Omega = F Psi F' + D,  D = diag(sigma_1^2..sigma_T^2)
Algorithm: ECM of Meng and Rubin (1993) as in Bai (2024, Section 6): CM1 (F, Psi), CM2 (delta, D),
CM3 replaced by the ECME GLS step of Remark 6 (theta1 = (alpha, beta, vec psi)).
Normalization IC1 (top r x r block of F = I_r) is re-imposed after each F update (rotation invariant for
alpha, beta, D).  an independent implementation; Bai's own program is not public."""
import numpy as np


def loglik(U, F, Psi, D):
    """Quasi log-likelihood / N for residuals U (N x T) with Omega = F Psi F' + D."""
    Om = F @ Psi @ F.T + np.diag(D)
    sign, ld = np.linalg.slogdet(Om)
    return -0.5 * ld - 0.5 * np.einsum('it,ts,is->', U, np.linalg.inv(Om), U) / len(U)


def fit(y, y0, x, r, maxit=20000, tol=1e-9, start=None, fix_gam=False):
    """y: N x T, y0: N, x: N x T x K. Returns dict with alpha, beta, D, iterations, loglik."""
    N, T = y.shape; K = x.shape[2]
    ylag = np.column_stack([y0, y[:, :-1]])
    X = np.concatenate([ylag[:, :, None], x], 2)                  # N x T x (1+K)
    W = np.column_stack([y0, x.reshape(N, -1)])                   # N x (1+TK)  (w_i = vec(x_i'))
    W = W - W.mean(0)                                             # centring only re-defines delta
    q = W.shape[1]
    # starting values: pooled OLS with time effects, principal components of residuals
    yc = y - y.mean(0); Xc = X - X.mean(0)
    gam = np.linalg.lstsq(Xc.reshape(N * T, -1), yc.ravel(), rcond=None)[0] if start is None else start
    E = y - X @ gam
    delta = E.mean(0); Ec = E - delta
    _, s, Vt = np.linalg.svd(Ec, full_matrices=False)
    F = Vt[:r].T * s[:r] / np.sqrt(N)
    F = F @ np.linalg.inv(F[:r]); Psi = np.eye(r) * 1.0
    Lam = Ec @ F @ np.linalg.inv(F.T @ F); Psi = np.cov(Lam.T).reshape(r, r)
    D = np.maximum(((Ec - Lam @ F.T) ** 2).mean(0), 1e-3)
    psi = np.zeros((r, q))
    old = -np.inf
    hist = []
    for it in range(maxit):
        # E-step
        U = y - delta - X @ gam - W @ psi.T @ F.T
        Om = F @ Psi @ F.T + np.diag(D); Oi = np.linalg.inv(Om)
        Peta = Psi @ F.T @ Oi                                     # r x T
        eta = U @ Peta.T                                          # N x r
        Veta = Psi - Peta @ F @ Psi
        Eee = eta.T @ eta / N + Veta                              # mean E(eta eta')
        # CM1: F and Psi
        V = y - delta - X @ gam                                   # N x T
        S = W @ psi.T + eta                                       # N x r  (psi W_i + eta_i)
        num = V.T @ S / N
        den = (W @ psi.T).T @ (W @ psi.T) / N + eta.T @ (W @ psi.T) / N + (W @ psi.T).T @ eta / N + Eee
        F = num @ np.linalg.inv(den)
        Psi = Eee
        H = np.linalg.inv(F[:r]); F = F @ H; Hi = np.linalg.inv(H)
        Psi = Hi @ Psi @ Hi.T; psi = Hi @ psi; eta = eta @ Hi.T; Veta = Hi @ Veta @ Hi.T
        # CM2: delta and D
        delta = (y - X @ gam - W @ psi.T @ F.T - eta @ F.T).mean(0)
        U2 = y - delta - X @ gam - W @ psi.T @ F.T
        D = np.maximum((U2 ** 2).mean(0) - 2 * np.einsum('it,it->t', eta @ F.T, U2) / N
                       + np.einsum('tr,rs,ts->t', F, eta.T @ eta / N + Veta, F), 1e-8)
        # CM3 (ECME, Remark 6): GLS for theta1 = (gamma, vec psi) with Omega at the new (F, Psi, D)
        Om = F @ Psi @ F.T + np.diag(D); Oi = np.linalg.inv(Om)
        Lc = np.linalg.cholesky(Oi)                                   # Oi = Lc Lc'
        XL = np.einsum('itk,ts->isk', X, Lc)                          # N x T x (1+K)
        FL = Lc.T @ F                                                 # T x r
        WF = np.einsum('iq,tr->itqr', W, FL).reshape(N, T, -1)        # vec order (q, r)
        Z = np.concatenate([XL, WF], 2).reshape(N * T, -1)
        A = Z.T @ Z
        b = Z.T @ ((y - delta) @ Lc).ravel()
        if fix_gam:
            k1 = 1 + K
            th2 = np.linalg.solve(A[k1:, k1:], b[k1:] - A[k1:, :k1] @ gam)
            psi = th2.reshape(q, r).T
        else:
            th = np.linalg.solve(A, b)
            gam = th[:1 + K]; psi = th[1 + K:].reshape(q, r).T
        U = y - delta - X @ gam - W @ psi.T @ F.T
        ll = loglik(U, F, Psi, D); hist.append(ll)
        if abs(ll - old) < tol * (1 + abs(ll)):
            break
        old = ll
    return dict(alpha=gam[0], beta=gam[1:], D=D, F=F, Psi=Psi, iters=it + 1, loglik=ll, converged=it + 1 < maxit, hist=np.array(hist))


def profile(y, y0, x, r):
    """Profile quasi log-likelihood over (F, Psi, D): delta, (alpha, beta, psi) concentrated out by GLS."""
    N, T = y.shape; K = x.shape[2]
    ylag = np.column_stack([y0, y[:, :-1]])
    X = np.concatenate([ylag[:, :, None], x], 2); X = X - X.mean(0)
    W = np.column_stack([y0, x.reshape(N, -1)]); W = W - W.mean(0)
    yc = y - y.mean(0); q = W.shape[1]
    nF = (T - r) * r; nP = r * (r + 1) // 2

    def unpack(p):
        F = np.vstack([np.eye(r), p[:nF].reshape(T - r, r)])
        Lp = np.zeros((r, r)); Lp[np.tril_indices(r)] = p[nF:nF + nP]
        return F, Lp @ Lp.T, np.exp(p[nF + nP:])

    def negll(p, full=False):
        F, Psi, D = unpack(p)
        Om = F @ Psi @ F.T + np.diag(D)
        fail = (np.inf, None) if full else 1e10
        try:
            Lc = np.linalg.cholesky(np.linalg.inv(Om))
            XL = np.einsum('itk,ts->isk', X, Lc)
            WF = np.einsum('iq,tr->itqr', W, Lc.T @ F).reshape(N, T, -1)
            Z = np.concatenate([XL, WF], 2).reshape(N * T, -1); yl = (yc @ Lc).ravel()
            if not (np.all(np.isfinite(Z)) and np.all(np.isfinite(yl))):
                return fail
            th = np.linalg.lstsq(Z, yl, rcond=None)[0]
        except np.linalg.LinAlgError:
            return fail
        e = yl - Z @ th
        val = 0.5 * np.linalg.slogdet(Om)[1] + 0.5 * e @ e / N
        return (val, th) if full else val

    def negll_grad(p):
        F, Psi, D = unpack(p)
        Om = F @ Psi @ F.T + np.diag(D)
        try:
            Oi = np.linalg.inv(Om); Lc = np.linalg.cholesky(Oi)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(p)
        XL = np.einsum('itk,ts->isk', X, Lc)
        WF = np.einsum('iq,tr->itqr', W, Lc.T @ F).reshape(N, T, -1)
        Z = np.concatenate([XL, WF], 2).reshape(N * T, -1); yl = (yc @ Lc).ravel()
        if not (np.all(np.isfinite(Z)) and np.all(np.isfinite(yl))):
            return 1e10, np.zeros_like(p)
        try:
            th = np.linalg.lstsq(Z, yl, rcond=None)[0]
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(p)
        k1 = X.shape[2]; psi = th[k1:].reshape(q, r).T
        E = yc - X @ th[:k1] - W @ psi.T @ F.T                       # residuals, N x T
        S = E.T @ E / N
        val = 0.5 * np.linalg.slogdet(Om)[1] + 0.5 * np.sum(Oi * S)
        if not np.isfinite(val):
            return 1e10, np.zeros_like(p)
        G = Oi - Oi @ S @ Oi                                          # d val = 0.5 tr(G dOmega) (envelope)
        gF = (G @ F @ Psi)[r:]                                        # Omega depends on F twice
        Lp = np.zeros((r, r)); Lp[np.tril_indices(r)] = p[nF:nF + nP]
        gL = (F.T @ G @ F @ Lp)[np.tril_indices(r)]
        gD = 0.5 * np.diag(G) * D
        # the mean term F psi W also depends on F; envelope in (theta) only, so add its direct effect
        gF_mean = -(Oi @ E.T @ (W @ psi.T) / N)[r:]
        return val, np.r_[(gF + gF_mean).ravel(), gL, gD]

    def pack(F, Psi, D):
        Lp = np.linalg.cholesky(Psi + 1e-10 * np.eye(r))
        return np.r_[F[r:].ravel(), Lp[np.tril_indices(r)], np.log(D)]
    profile.grad = negll_grad
    return negll, pack, unpack


def fit_polished(y, y0, x, r, em_iters=300):
    """EM start (em_iters iterations), then quasi-Newton on the profile likelihood."""
    from scipy.optimize import minimize
    K = x.shape[2]
    s = fit(y, y0, x, r, maxit=em_iters, tol=0)
    negll, pack, unpack = profile(y, y0, x, r)
    p0 = pack(s['F'], s['Psi'], s['D'])
    res = minimize(profile.grad, p0, jac=True, method='BFGS', options=dict(gtol=1e-7, maxiter=5000))
    val, th = negll(res.x, full=True)
    return dict(alpha=th[0], beta=th[1:1 + K], loglik=-val, em_loglik=s['loglik'], converged=res.success,
                iters=res.nit, nfev=res.nfev, msg=res.message)


def fit_multistart(y, y0, x, r, alphas=(-0.5, 0.0, 0.3, 0.6, 0.9, 1.2), em_iters=200):
    """Multi-start quasi-FIML: for each alpha0 in a grid (plus the default start), beta0 by OLS of
    (y - alpha0 ylag) on x with time effects; EM with (alpha, beta) held at the start for em_iters
    iterations, then quasi-Newton on the profile likelihood with all parameters free.
    The solution with the highest likelihood is returned (Bai and Mones 2026: the population criterion
    has a unique maximizer, so distinct finite-sample optima are numerical, not identification, issues)."""
    from scipy.optimize import minimize
    N, T = y.shape; K = x.shape[2]
    ylag = np.column_stack([y0, y[:, :-1]])
    negll, pack, unpack = profile(y, y0, x, r)
    xc = (x - x.mean(0)).reshape(N * T, K)
    best, sols = None, []
    for a0 in (None,) + tuple(alphas):
        try:
            with np.errstate(all='ignore'):
                if a0 is None:
                    s = fit(y, y0, x, r, maxit=em_iters, tol=0)
                else:
                    yy = y - a0 * ylag; b0 = np.linalg.lstsq(xc, (yy - yy.mean(0)).ravel(), rcond=None)[0]
                    s = fit(y, y0, x, r, maxit=em_iters, tol=0, start=np.r_[a0, b0], fix_gam=True)
                res = minimize(profile.grad, pack(s['F'], s['Psi'], s['D']), jac=True, method='BFGS', options=dict(gtol=1e-7, maxiter=5000))
                v, th = negll(res.x, full=True)
            if not np.isfinite(v):
                continue
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            continue
        sols.append((v, th[0]))
        if best is None or v < best[0]:
            best = (v, th, res)
    if best is None:
        raise np.linalg.LinAlgError('all starting values failed')
    v, th, res = best
    a_sorted = sorted(sols) + [(np.inf, np.nan)]
    return dict(alpha=th[0], beta=th[1:1 + K], loglik=-v, n_starts=len(sols),
                spread=max(a for _, a in sols) - min(a for _, a in sols),
                second_gap=a_sorted[1][0] - a_sorted[0][0])
