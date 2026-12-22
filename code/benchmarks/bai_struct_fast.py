"""Bai (2024)-type quasi-FIML for the JBA structural system (predetermined regressors; Bai 2024, Section 3 idea).

Structural system (same as the JBA paper), t = p+1..T:
  u_t = y_t - phi y_{t-1} - beta'x_t            = delta_yt + lambda_i'f_t + eps_t
  v_t = x_t - sum_h gamma_h u*_{t-h}            = delta_xt + (factor terms) + v_t,   u*_s = y_s - phi y_{s-1} - beta'x_s
  Cov(eps_t, v_t) = 0  (the JBA auxiliary independence restriction; without it beta is not identified)
Likelihood conditional on the first p periods (Bai's conditional approach): loadings projected on the initial block
c_i = (y_0..y_p, x_1..x_p).  Stacked residual e_i(theta) (length T' m, m = 1+K, T' = T-p):
  e_i = delta + Pi psi c_i + Pi eta_i + zeta_i,   Omega = Pi Psi Pi' + Sigma,
  Sigma block diagonal by period with blocks diag(s_ut, S_vt) (S_vt full K x K).
The transformation (y_t, x_t) -> (u_t, v_t) has unit Jacobian.  delta and psi are concentrated out by GLS;
theta = (phi, beta, gamma) and (Pi, Psi, Sigma) are estimated jointly by BFGS with an analytic gradient.
Pi is free by period (lagged factor combinations are absorbed); its rank R = r * (number of distinct loading
vectors) is supplied.  This is an independent construction in the spirit of Bai (2024); it is not Bai's program, and Bai's
Section 3 uses a reduced-form VAR rather than this structural parametrization."""
import numpy as np
from scipy.optimize import minimize


class Model:
    def __init__(self, y, y0, x, p, R):
        """y: N x T, y0: N, x: N x T x K, p: feedback order, R: factor rank of the stacked system."""
        self.N, self.T = y.shape; self.K = x.shape[2]; self.p = p; self.R = R
        self.Yf = np.column_stack([y0, y])                  # index 0..T
        self.Xf = np.concatenate([np.full((self.N, 1, self.K), np.nan), x], 1)   # index 1..T
        self.m = 1 + self.K; self.Tp = self.T - p; self.d = self.Tp * self.m
        C = np.column_stack([self.Yf[:, :p + 1]] + ([x[:, :p].reshape(self.N, -1)] if p else []))
        self.C = C - C.mean(0); self.q = self.C.shape[1]
        nK = self.K * (self.K + 1) // 2
        self.sizes = dict(theta=1 + self.K + self.K * p, Pi=(self.d - R) * R, Psi=R * (R + 1) // 2,
                          su=self.Tp, Sv=self.Tp * nK)
        self.tri = np.tril_indices(self.K); self.triR = np.tril_indices(R)

    # ---------------------------------------------------------------- structural residuals and derivatives
    def resid(self, theta, deriv=False):
        N, T, K, p = self.N, self.T, self.K, self.p
        phi, beta = theta[0], theta[1:1 + K]; gam = theta[1 + K:].reshape(K, p) if p else np.zeros((K, 0))
        us = np.full((N, T + 1), np.nan)
        us[:, 1:] = self.Yf[:, 1:] - phi * self.Yf[:, :-1] - self.Xf[:, 1:] @ beta
        ts = np.arange(p + 1, T + 1)
        ey = us[:, ts]                                                   # N x T'
        ex = self.Xf[:, ts, :].copy()                                    # N x T' x K
        for h in range(1, p + 1):
            ex -= us[:, ts - h][:, :, None] * gam[:, h - 1][None, None, :]
        E = np.concatenate([ey[:, :, None], ex], 2).reshape(N, -1)      # per period [y, x1..xK]
        if not deriv:
            return E
        nth = len(theta); J = np.zeros((N, self.Tp, self.m, nth))
        dphi = -self.Yf[:, :-1]                                          # d us_t / d phi, index t-1 -> t
        J[:, :, 0, 0] = dphi[:, ts - 1]
        J[:, :, 0, 1:1 + K] = -self.Xf[:, ts, :]
        for h in range(1, p + 1):
            g = gam[:, h - 1]
            J[:, :, 1:, 0] -= dphi[:, ts - h - 1][:, :, None] * g[None, None, :]
            J[:, :, 1:, 1:1 + K] -= (-self.Xf[:, ts - h, :])[:, :, None, :] * g[None, None, :, None]
            for k in range(K):
                J[:, :, 1 + k, 1 + K + k * p + (h - 1)] = -us[:, ts - h]
        return E, J.reshape(N, self.d, nth)

    # ---------------------------------------------------------------- parameters
    def unpack(self, P):
        s = self.sizes; i = 0
        theta = P[i:i + s['theta']]; i += s['theta']
        Pi = np.vstack([np.eye(self.R), P[i:i + s['Pi']].reshape(self.d - self.R, self.R)]); i += s['Pi']
        Lp = np.zeros((self.R, self.R)); Lp[self.triR] = P[i:i + s['Psi']]; i += s['Psi']
        su = np.exp(P[i:i + s['su']]); i += s['su']
        Lv = np.zeros((self.Tp, self.K, self.K)); nK = len(self.tri[0])
        Lv[:, self.tri[0], self.tri[1]] = P[i:i + s['Sv']].reshape(self.Tp, nK)
        return theta, Pi, Lp, su, Lv

    def sigma(self, su, Lv):
        S = np.zeros((self.d, self.d))
        for t in range(self.Tp):
            b = t * self.m
            S[b, b] = su[t]; S[b + 1:b + self.m, b + 1:b + self.m] = Lv[t] @ Lv[t].T
        return S

    def pack(self, theta, Pi, Psi, su, Sv):
        H = np.linalg.inv(Pi[:self.R]); Pi = Pi @ H; Hi = np.linalg.inv(H); Psi = Hi @ Psi @ Hi.T
        Lp = np.linalg.cholesky(Psi + 1e-8 * np.eye(self.R))
        Lv = np.array([np.linalg.cholesky(S + 1e-8 * np.eye(self.K)) for S in Sv])
        return np.r_[theta, Pi[self.R:].ravel(), Lp[self.triR], np.log(su), Lv[:, self.tri[0], self.tri[1]].ravel()]

    # ---------------------------------------------------------------- objective and gradient
    def value_grad(self, P):
        N, d, R, q = self.N, self.d, self.R, self.q
        theta, Pi, Lp, su, Lv = self.unpack(P)
        Psi = Lp @ Lp.T
        Om = Pi @ Psi @ Pi.T + self.sigma(su, Lv)
        try:
            Oi = np.linalg.inv(Om); Lc = np.linalg.cholesky(Oi)
        except np.linalg.LinAlgError:
            return 1e10, np.zeros_like(P)
        E, J = self.resid(theta, deriv=True)
        Ec = E - E.mean(0)
        # GLS for psi (delta concentrated by centring): Pi psi c_i = (c_i' kron Pi) vec(psi)
        Zw = np.einsum('iq,dr->idqr', self.C, Lc.T @ Pi).reshape(N * d, q * R)
        ew = (Ec @ Lc).ravel()
        vpsi = np.linalg.lstsq(Zw, ew, rcond=None)[0]
        psi = vpsi.reshape(q, R).T                                     # R x q
        M = self.C @ psi.T @ Pi.T                                      # N x d
        Rr = Ec - M
        S = Rr.T @ Rr / N
        val = 0.5 * np.linalg.slogdet(Om)[1] + 0.5 * np.sum(Oi * S)
        G = Oi - Oi @ S @ Oi
        OR = Rr @ Oi                                                   # N x d
        g_theta = np.einsum('idk,id->k', J - J.mean(0), OR) / N
        g_Pi = (G @ Pi @ Psi - OR.T @ (self.C @ psi.T) / N)[R:]
        g_L = (Pi.T @ G @ Pi @ Lp)[self.triR]
        g_su = np.array([0.5 * G[t * self.m, t * self.m] * su[t] for t in range(self.Tp)])
        g_Lv = np.array([(G[t * self.m + 1:(t + 1) * self.m, t * self.m + 1:(t + 1) * self.m] @ Lv[t])[self.tri]
                         for t in range(self.Tp)]).ravel()
        return val, np.r_[g_theta, g_Pi.ravel(), g_L, g_su, g_Lv]

    # ---------------------------------------------------------------- starting values for the nuisance part
    def start(self, theta):
        E = self.resid(theta); Ec = E - E.mean(0)
        Ec = Ec - self.C @ np.linalg.lstsq(self.C, Ec, rcond=None)[0]
        U, s, Vt = np.linalg.svd(Ec, full_matrices=False)
        Pi = Vt[:self.R].T * s[:self.R] / np.sqrt(self.N)
        Lam = Ec @ Pi @ np.linalg.inv(Pi.T @ Pi)
        Psi = np.cov(Lam.T).reshape(self.R, self.R)
        res = Ec - Lam @ Pi.T; Sres = res.T @ res / self.N
        su = np.array([max(Sres[t * self.m, t * self.m], 1e-3) for t in range(self.Tp)])
        Sv = np.array([Sres[t * self.m + 1:(t + 1) * self.m, t * self.m + 1:(t + 1) * self.m] + 1e-3 * np.eye(self.K)
                       for t in range(self.Tp)])
        return self.pack(theta, Pi, Psi, su, Sv)


def fit(y, y0, x, p, R, theta_starts, maxiter=3000, method='BFGS'):
    """theta_starts: list of starting vectors (phi, beta, gamma).  Returns the highest-likelihood solution."""
    mdl = Model(y, y0, x, p, R)
    best = None; vals = []
    for th0 in theta_starts:
        P0 = mdl.start(np.asarray(th0, float))
        res = minimize(mdl.value_grad, P0, jac=True, method=method, options=dict(gtol=1e-6, maxiter=maxiter) if method == 'BFGS' else dict(maxiter=maxiter * 5, maxcor=30, ftol=1e-13, gtol=1e-7))
        vals.append((res.fun, res.x[0]))
        if best is None or res.fun < best.fun:
            best = res
    th = mdl.unpack(best.x)[0]
    K = x.shape[2]
    return dict(phi=th[0], beta=th[1:1 + K], gamma=th[1 + K:], negll=best.fun, success=best.success,
                nit=best.nit, starts=vals)


def fit_ecm(y, y0, x, p, R, theta0, maxit=1500, tol=1e-10, polish=False, theta_tol=2e-5, window=50):
    """ECM in the style of Bai (2024, Section 6) for the structural system.
    E-step for eta; CM1 (Pi, Psi); CM2 (delta, Sigma blocks with Cov(eps, v) = 0); CM3 (ECME) GLS for
    (phi, beta, psi) given gamma, then GLS for (gamma, psi) given (phi, beta): e_i(theta) is linear in each block.
    Optional final quasi-Newton polish of all parameters (analytic gradient)."""
    mdl = Model(y, y0, x, p, R)
    N, d, q, m, K = mdl.N, mdl.d, mdl.q, mdl.m, mdl.K
    C = mdl.C
    th = np.asarray(theta0, float).copy(); k1 = 1 + K
    P0 = mdl.start(th); _, Pi, Lp, su, Lv = mdl.unpack(P0); Psi = Lp @ Lp.T
    Sig = mdl.sigma(su, Lv)
    E = mdl.resid(th); delta = E.mean(0); psi = np.zeros((R, q))
    old = -np.inf; ll = -np.inf; hist = []

    def gls(Bblk, a, Oi):
        """Same joint GLS as original, profiling the Kronecker nuisance by SVD projection.
        This avoids constructing the N*d by q*R design; no covariance restriction added."""
        Lc = np.linalg.cholesky(Oi)
        Bc = Bblk - Bblk.mean(0); ac = a - a.mean(0)
        Bw = np.einsum('idk,ds->isk', Bc, Lc)
        aw = ac @ Lc
        # fitted nuisance subspace consists of Qc A Qp^T
        P = Lc.T @ Pi
        Uc, sc, Vc = np.linalg.svd(C, full_matrices=False)
        Up, sp, Vp = np.linalg.svd(P, full_matrices=False)
        tc = np.finfo(float).eps * max(C.shape) * sc[0] if sc.size else 0
        tp = np.finfo(float).eps * max(P.shape) * sp[0] if sp.size else 0
        Qc = Uc[:, sc > tc]; Qp = Up[:, sp > tp]
        def residual(A):
            return A - Qc @ (Qc.T @ A @ Qp) @ Qp.T
        X = np.stack([residual(Bw[:, :, j]) for j in range(Bw.shape[2])], -1)
        b = np.linalg.lstsq(X.reshape(N*d, -1), residual(aw).ravel(), rcond=None)[0]
        rem = aw - Bw @ b
        psi = (np.linalg.pinv(C) @ rem @ np.linalg.pinv(P.T)).T
        return b, psi

    for it in range(maxit):
        E, J = mdl.resid(th, deriv=True)
        Om = Pi @ Psi @ Pi.T + Sig; Oi = np.linalg.inv(Om)
        Rr = E - delta - C @ psi.T @ Pi.T
        Peta = Psi @ Pi.T @ Oi; eta = Rr @ Peta.T; Veta = Psi - Peta @ Pi @ Psi
        # CM1
        A = C @ psi.T + eta
        Pi = ((E - delta).T @ A / N) @ np.linalg.inv(A.T @ A / N + Veta)
        Psi = eta.T @ eta / N + Veta
        H = np.linalg.inv(Pi[:R]); Pi = Pi @ H; Hi = np.linalg.inv(H)
        Psi = Hi @ Psi @ Hi.T; psi = Hi @ psi; eta = eta @ Hi.T; Veta = Hi @ Veta @ Hi.T
        # CM2
        delta = (E - C @ psi.T @ Pi.T - eta @ Pi.T).mean(0)
        U = E - delta - C @ psi.T @ Pi.T - eta @ Pi.T
        S = U.T @ U / N + Pi @ Veta @ Pi.T
        Sig = np.zeros((d, d))
        for t in range(mdl.Tp):
            b = t * m
            Sig[b, b] = max(S[b, b], 1e-8)
            Sig[b + 1:b + m, b + 1:b + m] = S[b + 1:b + m, b + 1:b + m] + 1e-10 * np.eye(K)
        # CM3: (phi, beta) | gamma, then gamma | (phi, beta)
        Oi = np.linalg.inv(Pi @ Psi @ Pi.T + Sig)
        Bl = -J[:, :, :k1]; v1, psi = gls(Bl, E + Bl @ th[:k1], Oi); th[:k1] = v1
        if p:
            E, J = mdl.resid(th, deriv=True)
            Bg = -J[:, :, k1:]; v2, psi = gls(Bg, E + Bg @ th[k1:], Oi); th[k1:] = v2
        E = mdl.resid(th)
        delta = (E - C @ psi.T @ Pi.T).mean(0)
        Rr = E - delta - C @ psi.T @ Pi.T
        Om = Pi @ Psi @ Pi.T + Sig
        ll = -0.5 * np.linalg.slogdet(Om)[1] - 0.5 * np.sum(np.linalg.inv(Om) * (Rr.T @ Rr / N))
        hist.append(th[:k1].copy())
        if abs(ll - old) < tol * (1 + abs(ll)):
            break
        if len(hist) > window and np.max(np.abs(hist[-1] - hist[-1 - window])) < theta_tol:
            break   # (phi, beta) moved less than theta_tol over the last `window` iterations
        old = ll
    out = dict(theta=th.copy(), negll=-ll, iters=it + 1, polished=False, converged=it + 1 < maxit)
    if polish:
        su = np.array([Sig[t * m, t * m] for t in range(mdl.Tp)])
        Sv = np.array([Sig[t * m + 1:(t + 1) * m, t * m + 1:(t + 1) * m] for t in range(mdl.Tp)])
        P = mdl.pack(th, Pi, Psi, su, Sv)
        res = minimize(mdl.value_grad, P, jac=True, method='L-BFGS-B', options=dict(maxiter=2000, maxcor=30, ftol=1e-14, gtol=1e-8))
        if res.fun <= out['negll'] + 1e-9:
            out.update(theta=mdl.unpack(res.x)[0], negll=res.fun, polished=True, polish_iters=res.nit)
    return out


class ECM:
    """ECM map for the structural system as a function of a flat state vector (for SQUAREM acceleration)."""
    def __init__(self, mdl):
        self.m = mdl; M = mdl
        self.k1 = 1 + M.K
        self.sh = [('th', (M.sizes['theta'],)), ('Pi', (M.d, M.R)), ('Psi', (M.R, M.R)), ('Sig', (M.d, M.d)),
                   ('delta', (M.d,)), ('psi', (M.R, M.q))]

    def flat(self, s):
        return np.concatenate([np.asarray(s[k]).ravel() for k, _ in self.sh])

    def unflat(self, v):
        s, i = {}, 0
        for k, shp in self.sh:
            n = int(np.prod(shp)); s[k] = v[i:i + n].reshape(shp); i += n
        return s

    def loglik(self, s):
        M = self.m
        try:
            np.linalg.cholesky(s['Psi'] + 1e-12 * np.eye(M.R)); np.linalg.cholesky(s['Sig'])
            E = M.resid(s['th']); Rr = E - s['delta'] - M.C @ s['psi'].T @ s['Pi'].T
            Om = s['Pi'] @ s['Psi'] @ s['Pi'].T + s['Sig']
            sg, ld = np.linalg.slogdet(Om)
            if sg <= 0:
                return -np.inf
            return -0.5 * ld - 0.5 * np.sum(np.linalg.inv(Om) * (Rr.T @ Rr / M.N))
        except np.linalg.LinAlgError:
            return -np.inf

    def gls(self, Bblk, a, Oi, Pi):
        M = self.m; N, d, q, R = M.N, M.d, M.q, M.R
        Lc = np.linalg.cholesky(Oi)
        Bc = Bblk - Bblk.mean(0); ac = a - a.mean(0)
        Bw = np.einsum('idk,ds->isk', Bc, Lc)
        Ww = np.einsum('iq,dr->idqr', M.C, Lc.T @ Pi).reshape(N, d, q * R)
        Z = np.concatenate([Bw, Ww], 2).reshape(N * d, -1)
        sol = np.linalg.lstsq(Z, (ac @ Lc).ravel(), rcond=None)[0]
        nb = Bblk.shape[2]
        return sol[:nb], sol[nb:].reshape(q, R).T

    def step(self, s):
        M = self.m; N, d, R, m, K, C = M.N, M.d, M.R, M.m, M.K, M.C
        th = s['th'].copy(); Pi, Psi, Sig, delta, psi = s['Pi'], s['Psi'], s['Sig'], s['delta'], s['psi']
        E = M.resid(th)
        Oi = np.linalg.inv(Pi @ Psi @ Pi.T + Sig)
        Rr = E - delta - C @ psi.T @ Pi.T
        Peta = Psi @ Pi.T @ Oi; eta = Rr @ Peta.T; Veta = Psi - Peta @ Pi @ Psi
        A = C @ psi.T + eta
        Pi = ((E - delta).T @ A / N) @ np.linalg.inv(A.T @ A / N + Veta)
        Psi = eta.T @ eta / N + Veta
        H = np.linalg.inv(Pi[:R]); Pi = Pi @ H; Hi = np.linalg.inv(H)
        Psi = Hi @ Psi @ Hi.T; psi = Hi @ psi; eta = eta @ Hi.T; Veta = Hi @ Veta @ Hi.T
        delta = (E - C @ psi.T @ Pi.T - eta @ Pi.T).mean(0)
        U = E - delta - C @ psi.T @ Pi.T - eta @ Pi.T
        S = U.T @ U / N + Pi @ Veta @ Pi.T
        Sig = np.zeros((d, d))
        for t in range(M.Tp):
            b = t * m
            Sig[b, b] = max(S[b, b], 1e-8)
            Sig[b + 1:b + m, b + 1:b + m] = S[b + 1:b + m, b + 1:b + m] + 1e-10 * np.eye(K)
        Oi = np.linalg.inv(Pi @ Psi @ Pi.T + Sig)
        E, J = M.resid(th, deriv=True); k1 = self.k1
        Bl = -J[:, :, :k1]; v1, psi = self.gls(Bl, E + Bl @ th[:k1], Oi, Pi); th[:k1] = v1
        if M.p:
            E, J = M.resid(th, deriv=True)
            Bg = -J[:, :, k1:]; v2, psi = self.gls(Bg, E + Bg @ th[k1:], Oi, Pi); th[k1:] = v2
        E = M.resid(th)
        delta = (E - C @ psi.T @ Pi.T).mean(0)
        return dict(th=th, Pi=Pi, Psi=Psi, Sig=Sig, delta=delta, psi=psi)


def fit_squarem(y, y0, x, p, R, theta0, maxit=300, tol=1e-11, theta_tol=1e-6):
    """ECM accelerated by SQUAREM (Varadhan and Roland 2008, scheme S3) with monotonicity safeguard.
    Each cycle = 3 ECM evaluations; a cycle that lowers the likelihood falls back to two plain ECM steps."""
    mdl = Model(y, y0, x, p, R); ec = ECM(mdl)
    th = np.asarray(theta0, float).copy()
    P0 = mdl.start(th); _, Pi, Lp, su, Lv = mdl.unpack(P0)
    s = dict(th=th, Pi=Pi, Psi=Lp @ Lp.T, Sig=mdl.sigma(su, Lv), delta=mdl.resid(th).mean(0), psi=np.zeros((R, mdl.q)))
    s = ec.step(s); x0 = ec.flat(s); ll = ec.loglik(s); k1 = 1 + mdl.K
    for it in range(maxit):
        s1 = ec.step(ec.unflat(x0)); x1 = ec.flat(s1)
        s2 = ec.step(s1); x2 = ec.flat(s2)
        r = x1 - x0; v = x2 - 2 * x1 + x0
        nv = np.linalg.norm(v)
        alpha = -np.linalg.norm(r) / nv if nv > 0 else -1.0
        alpha = min(alpha, -1.0)
        xn = x0 - 2 * alpha * r + alpha ** 2 * v
        try:
            sn = ec.step(ec.unflat(xn)); lln = ec.loglik(sn)
        except np.linalg.LinAlgError:
            lln = -np.inf
        ll2 = ec.loglik(s2)
        if not np.isfinite(lln) or lln < ll2:
            sn, lln = s2, ll2
        xnew = ec.flat(sn)
        dth = np.max(np.abs(xnew[:k1] - x0[:k1]))
        x0, llold, ll = xnew, ll, lln
        if dth < theta_tol and abs(ll - llold) < tol * (1 + abs(ll)):
            break
    s = ec.unflat(x0)
    return dict(theta=s['th'].copy(), negll=-ll, iters=it + 1, converged=it + 1 < maxit)
