"""IFE, MW, IV2 and DCCEP for the extended study, built on code/benchmarks. The JBA estimator is not included."""
import os
for _k in('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ.setdefault(_k,'1')
import sys; from pathlib import Path; import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'/'benchmarks')); import ife,mw2017,iv2_nsyc,dccep
def regressor_rank(X,R=8):
    n,t,K=X.shape; M=X.transpose(1,0,2).reshape(t,-1); ev=np.sort(np.linalg.eigvalsh(M@M.T))[::-1]; c=n*K; return min(range(1,min(R,t-2)+1),key=lambda r:np.log(ev[r:].sum()/(c*t))+r*(c+t)/(c*t)*np.log(min(c,t)))
def estimate(y,ylag,x,xpre,r,bandwidth,lags,iv_standardized=True):
    """Arrays are T x N (x K); xpre is x one period before the sample. Regressors are standardized; estimates are in original units.
    IV2 depends on the scaling of x when K>1: the volume study uses standardized regressors, the simulations use original units."""
    zo=np.concatenate([ylag.T[:,:,None],x.transpose(1,0,2)],2); sd=x.std((0,1)); D=np.r_[1,1/sd]; z=np.concatenate([ylag.T[:,:,None],(x/sd).transpose(1,0,2)],2); b=ife.fit(y.T,z,r)[0]; o=dict(IFE=b*D,MW=mw2017.correction(y.T,z,b,r,bandwidth)[0]*D,IV2=iv2_nsyc.iv2(y.T,z,regressor_rank(z[:,:,1:]),r,xpre/sd)[0]*D if iv_standardized else iv2_nsyc.iv2(y.T,zo,regressor_rank(zo[:,:,1:]),r,xpre)[0])
    T=len(y); a=np.column_stack([y.mean(1),z.mean(0)]); d=np.column_stack([np.ones(T-lags)]+[a[lags-k:T-k] for k in range(lags+1)]); o['DCCEP']=dccep.empirical(y.T,z,lags)*D if T-lags-np.linalg.matrix_rank(d)>=2 else None; return o
