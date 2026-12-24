"""Builds the volume-volatility panels of Section 7.  python prepare_volume.py all_stocks_5yr.csv outdir

Dates used in each step
  week            block of 5 trading days, counted back from the last day (251 weeks from 1,259 days)
  volume (V)      100*log(mean daily volume)
  volatility (S)  50*log(mean of squared log(high/low))      absolute return (A): |weekly log return|*100      return (R)
  surprise, week s   stock-level regression on data before s only: R uses lags 1 and 2; V, S, A use the last value and the mean
                  of the last 4 weeks. Loadings of 5 principal components come from the regression errors before s; the
                  component values in week s come from the cross section of week s. First surprise: week 80 (0-based).
  split           numpy default_rng(2026) permutation of the valid tickers in alphabetical order; first half = exploration
  order           split, then filters within each half, then removal of stocks with an SD above twice the median of the half
                  (outcome over all weeks, each regressor over all available weeks), separately for each K
  outcome         V minus its value in week 0
"""
import sys,hashlib,json; from pathlib import Path; import numpy as np,pandas as pd
f=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True); SHA='6aea253cd19de60b568143991aaf1fa482456565c389205658d236e595e716cf'
h=hashlib.sha256(f.read_bytes()).hexdigest(); print('file hash','matches' if h==SHA else 'DIFFERS FROM THE PAPER',h)
d=pd.read_csv(f); P={k:d.pivot(index='date',columns='Name',values=k) for k in('high','low','close','volume')}
ok=np.logical_and.reduce([(v.notna()&(v>0)).all().values for v in P.values()])&(P['high']>=P['low']).all().values; tick=np.array(P['close'].columns)[ok]; P={k:v.loc[:,ok].values for k,v in P.items()}
explore=np.zeros(len(tick),bool); explore[np.random.default_rng(2026).permutation(len(tick))[:len(tick)//2]]=True
H=5; n=(len(P['close'])-1)//H; s0=len(P['close'])-n*H; blk=lambda a:a[s0:].reshape(n,H,-1); ret=100*np.diff(np.log(P['close']),axis=0)[-n*H:].reshape(n,H,-1).sum(1)
Z=dict(V=100*np.log(blk(P['volume']).mean(1)),S=50*np.log(blk(np.log(P['high']/P['low'])**2).mean(1)),R=ret,A=np.abs(ret))
def surprise(z,kind,first=80,npc=5):
    T,N=z.shape; o=np.full((T,N),np.nan); c=np.vstack([np.zeros((1,N)),np.cumsum(z,0)]); B=np.full((T,N,3),1.)
    if kind=='R': q=2; B[1:,:,1]=z[:-1]; B[2:,:,2]=z[:-2]
    else: q=4; B[1:,:,1]=z[:-1]; B[4:,:,2]=(c[4:T]-c[:T-4])/4
    for s in range(first,T):
        X,Y=B[q:s],z[q:s]; b=np.linalg.solve(np.einsum('tni,tnj->nij',X,X),np.einsum('tni,tn->ni',X,Y)[...,None])[...,0]; e=Y-np.einsum('tni,ni->tn',X,b); w=z[s]-(B[s]*b).sum(1)
        C=np.column_stack([np.ones(N),np.linalg.svd(e,full_matrices=False)[2][:npc].T*np.sqrt(N)]); o[s]=w-C@np.linalg.lstsq(C,w,rcond=None)[0]
    return o
rows=[]
for half,m in(('confirmation',~explore),('exploration',explore)):
    V=Z['V'][:,m]; X={k:surprise(Z[k][:,m],k) for k in 'SRA'}
    for K in(1,2,3):
        ks='SRA'[:K]; sd=[V.std(0)]+[np.nanstd(X[k],0) for k in ks]; keep=np.logical_and.reduce([a<=2*np.median(a) for a in sd]); y=(V-V[:1])[:,keep]; x=np.stack([X[k] for k in ks],2)[:,keep]; t=82
        np.savez_compressed(out/f'{half}_K{K}.npz',y=y[t:],ylag=y[t-1:-1],x=x[t-1:-1],xlag=x[t-2:-2],tickers=tick[m][keep].astype(str)); rows+=[dict(half=half,K=K,ticker=a) for a in tick[m][keep]]; print(half,'K',K,'T,N',y[t:].shape)
pd.DataFrame(rows).to_csv(out/'tickers_used.csv',index=False); pd.DataFrame(dict(ticker=tick,half=np.where(explore,'exploration','confirmation'))).to_csv(out/'split.csv',index=False)
