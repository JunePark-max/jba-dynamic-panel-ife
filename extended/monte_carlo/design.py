"""Fixed designs. Written before any large run (2026-12-23)."""
import numpy as np
BETA={1:[.5],2:[.5,.3],3:[.5,.3,-.3]}
PI={1:[[.2,.1]],2:[[.2,-.1,.1],[.1,.2,.1]],3:[[.2,-.1,0,.1],[.1,.2,0,.1],[0,0,.2,0]]}      # rows: own/cross x lags, then y lag
GAM={1:[[.6],[.2]],2:[[.6,.3],[.2,-.2]],3:[[.6,.3,0],[.2,-.2,0]]}                              # rows: shock lag 1, 2
DYN={'restricted':(0,1),'dynamic_feedback':(1,1),'dynamic_only':(1,0)}
SIZES=[(100,20),(300,20),(100,50),(300,50),(300,100)]
STRESS=['skewed','phi0','phi0_constfactor','het_unit','het_loading','het_time','v_ar','x_lag2','feedback3']   # K=2, phi=.5
CAL=['iid','unit_var','resampled']
def draw(rg,N,T,K,phi,dyn,case='base',r=2,burn=100):
    b=np.array(BETA[K],float); a,g=DYN[dyn]; Pi=a*np.array(PI[K],float); G=g*np.array(GAM[K],float); f0=.8
    if case.startswith('phi0'): phi=0.
    if case=='phi0_constfactor': r=1
    if case=='feedback3': G=np.vstack([G,[.3]*K])
    n=T+1+burn; f=np.zeros((n,r)); S=.5*np.eye(K)+.5; L=np.linalg.cholesky(S)
    for t in range(1,n): f[t]=f0*f[t-1]+.6*rg.normal(size=r)
    if case=='phi0_constfactor': f[:]=1.
    la=rg.normal(size=(N,r)); de=np.stack([.4*la]+[.4*rg.normal(size=(N,r)) for _ in range(K-1)])
    e=(lambda s:rg.exponential(size=s)-1) if case=='skewed' else (lambda s:rg.normal(size=s))
    u=e((n,N)); v=e((n,N,K))@L.T
    if case in('het_unit','het_loading'):
        h=np.exp(.8*rg.normal(size=N)) if case=='het_unit' else .3+(la**2).sum(1); h=h/h.mean(); u*=np.sqrt(h); v*=np.sqrt(h)[:,None]
    if case=='het_time': h=np.where(np.arange(n)>burn+T//2,1.6,.4); u*=np.sqrt(h)[:,None]; v*=np.sqrt(h)[:,None,None]
    if case=='v_ar':
        for t in range(1,n): v[t]+=-.13*v[t-1]
    y=np.zeros((n,N)); x=np.zeros((n,N,K))
    for t in range(3,n):
        x[t]=np.einsum('knr,r->nk',de,f[t])+x[t-1]@Pi[:,:K].T+np.outer(y[t-1],Pi[:,K])+v[t]
        if case=='x_lag2': x[t]+=.15*x[t-2]
        for j in range(len(G)): x[t]+=np.outer(u[t-1-j],G[j])
        y[t]=phi*y[t-1]+x[t]@b+la@f[t]+u[t]
    return y[burn-1:],x[burn-1:],np.r_[phi,b],r        # one extra pre-date: x at date -1 is used by IV2 only
def draw_cal(rg,c,case,burn=50):
    """Panel built from the fitted European producer-price model (extended estimates)."""
    F,la,de,U,Vr=c['F'],c['Lam'],c['Del'],c['U'],c['Vr']; T,r=F.shape; N=la.shape[0]; K=de.shape[0]; th,Pi,G=c['th'],c['Pi'],c['G']; n=T+1+burn
    if case=='resampled':
        j=np.arange(N); u=U[rg.integers(0,T,size=(n,N)),j]; v=Vr[rg.integers(0,T,size=(n,N)),j]    # resample dates within unit; u and v drawn separately so that E(u v)=0
    else:
        su=U.std(0) if case=='unit_var' else np.full(N,np.sqrt((U**2).mean())); u=rg.normal(size=(n,N))*su
        w=np.linalg.cholesky(np.einsum('tij,tik->jk',Vr,Vr)/(T*N)); v=rg.normal(size=(n,N,K))@w.T
        if case=='unit_var': v*=np.sqrt(((Vr**2).mean(0)/(Vr**2).mean((0,1))).mean(1))[:,None]
    f=np.zeros((n,r)); f[burn+1:]=F; y=np.zeros((n,N)); x=np.zeros((n,N,K))
    for t in range(2,n):
        x[t]=np.einsum('knr,r->nk',de,f[t])+x[t-1]@Pi[:,:K].T+np.outer(y[t-1],Pi[:,K])+v[t]
        for j in range(len(G)): x[t]+=np.outer(u[t-1-j],G[j])
        y[t]=th[0]*y[t-1]+x[t]@th[1:]+la@f[t]+u[t]
    return y[burn-1:],x[burn-1:],th,r
