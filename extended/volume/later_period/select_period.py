"""python select_period.py stock_data_2018_2023.csv.gz later.csv   then   python ../prepare_volume.py later.csv outdir
(prepare_volume.py will report that the file hash differs from the V3 file; this is expected here.)
Keeps the first 1,259 trading days after 2018-02-07 and the stocks with complete valid records."""
import sys,numpy as np,pandas as pd
d=pd.read_csv(sys.argv[1]); a=[x for x in sorted(d.date.unique()) if x>'2018-02-07'][:1259]; q=d[d.date.isin(a)]; P={k:q.pivot(index='date',columns='Name',values=k) for k in('high','low','close','volume')}
ok=np.logical_and.reduce([(v.notna()&(v>0)).all().values for v in P.values()])&(P['high']>=P['low']).all().values; T=P['close'].columns[ok]; q[q.Name.isin(T)].drop(columns='symbol').to_csv(sys.argv[2],index=False); print(len(T),'stocks',a[0],a[-1])
