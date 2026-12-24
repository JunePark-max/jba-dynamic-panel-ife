"""Regenerates a few of the 22,300 panels and compares IFE, MW, IV2 and DCCEP with the archived estimates.  python check_benchmarks.py"""
import sys,json,zlib; from pathlib import Path; H=Path(__file__).resolve().parent; sys.path[:0]=[str(H.parent),str(H)]; import numpy as np,pandas as pd,bench,design
def panel(kind,spec,rep):
    g=np.random.default_rng([20261223,zlib.crc32(json.dumps([kind,spec]).encode()),rep])
    if kind=='cal': y,x,th,r=design.draw_cal(g,dict(np.load(H/f'calib_K{spec[0]}.npz')),spec[1])
    else: K,N,T,phi,dyn,case=spec; y,x,th,r=design.draw(g,N,T,K,phi,dyn,case)
    return y[1:],x,th,r
if __name__=='__main__':
    D=pd.read_csv(H/'all_panels.csv.gz',low_memory=False); w=0
    for k,s in(('main',[1,100,20,.5,'dynamic_feedback','base']),('main',[2,300,50,.8,'restricted','base']),('main',[3,300,100,.5,'dynamic_only','base']),('stress',[2,100,20,.5,'dynamic_feedback','het_time']),('cal',[1,'resampled'])):
        y,x,th,r=panel(k,s,0); T=len(y)-1; b=bench.estimate(y[1:],y[:-1],x[2:],x[1],r,{20:4,50:5,67:5}.get(T,6),4,iv_standardized=False); q=D[(D.kind==k)&(D.spec==json.dumps(s))&(D.rep==0)].set_index('method')
        for m,e in b.items():
            if e is None: continue
            d=max(abs(e[j]-th[j]-q.loc[m,f'e{j}']) for j in range(len(e))); w=max(w,d) ; print(k,s,m,f'{d:.1e}')
    print('largest difference',f'{w:.1e}')
