"""Short-window comparison. Without arguments: counts and table from the archived estimates (all estimators, including JBA).
With a folder made by prepare_volume.py: re-estimates IFE, MW, IV2 and DCCEP in all 72 windows and compares them with the archive.
python compare_windows.py [earlier|later] [PANELS]"""
import sys,json; from pathlib import Path; H=Path(__file__).resolve().parent; sys.path.insert(0,str(H.parent)); import numpy as np
def report(d):
    n=0; c={m:0 for m in('MW','IFE','IV2','DCCEP')}
    for b in d['benchmark']:
        for T in(42,21):
            g=[z for z in d['windows'] if (z['half'],z['K'],z['T0'])==(b['half'],b['K'],T) and z['JBA']]; f=lambda m:np.sqrt(((np.array([z[m] for z in g])-b['MW'])**2).mean(0)); n+=b['K']+1; print(f"{b['half']:13s} K={b['K']} T={T} {len(g)} windows",{m:f(m).round(3).tolist() for m in('JBA','MW','DCCEP')})
            for m in c: c[m]+=int((f('JBA')<f(m)).sum())
    print('JBA is closer to the 169-week benchmark than',c,'of',n,'comparisons; JBA failed in',sum(z['JBA'] is None for z in d['windows']),'of',len(d['windows']),'windows')
if __name__=='__main__':
    p=sys.argv[1] if len(sys.argv)>1 else 'earlier'; d=json.load(open(H/'results'/f'{p}_windows.json')); report(d)
    if len(sys.argv)>2:
        import bench; w=0
        for q in d['windows']:
            z=np.load(Path(sys.argv[2])/f"{q['half']}_K{q['K']}.npz"); T=q['T0']; a=169-(169//T)*T+q['i']*T; y,l,x,xl=(z[k][a:a+T] for k in('y','ylag','x','xlag')); o=bench.estimate(y,l,x,xl[0],q['r'],5 if T>30 else 4,int(T**(1/3)+1e-9)); w=max([w]+[np.abs(o[m]-q[m]).max() for m in o if q[m]])
        print(f'largest difference between re-estimated and archived benchmark estimates: {w:.1e}')
