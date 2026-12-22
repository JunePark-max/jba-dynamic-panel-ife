"""Rebuild Bai comparison table from the two supplied result archives.
Reads results/bai_comparison/.
"""
from pathlib import Path
from zipfile import ZipFile
import numpy as np,pandas as pd
REPO=Path(__file__).resolve().parents[2]; B=REPO/'results'/'bai_comparison'; root=REPO/'tables'
d=pd.read_csv(B/'compare_results.csv'); b=pd.read_csv(B/'benchmarks_from_E1.csv')
key=['K','rho','N','T','persistence','lag','rep']
g=d.query("variant=='oracle' and error!=error").merge(b.query("method=='JBA'"),on=key,suffixes=('_B','_J'),validate='one_to_one')
rows=[]
for (K,T,p),x in g.groupby(['K','T','lag']):
 rec=dict(K=K,T=T,lag=p)
 for c,truth in zip(['phi','b1','b2','b3'][:K+1],[x.persistence,.7,.5,-.3]):
  rec[c]=np.sqrt(np.mean((x[c+'_J']-truth)**2)/np.mean((x[c+'_B']-truth)**2))
 rows.append(rec)
short=pd.DataFrame(rows)
long=pd.read_csv(B/'large_T'/'summary.csv').query("subset=='all_finite'").pivot(index=['K','T','lag'],columns='coefficient',values='JBA_over_Bai_rmse').reset_index()
lines=[r'\begin{table}[!htbp]',r'\centering\small',r'\caption{JBA-to-structural-quasi-FIML RMSE ratios, matched panels.}\label{tab:bai_ratio}',r'\begin{tabular}{rrrrrrr}',r'\toprule',r'$K$ & $T$ & $p_0$ & $\phi$ & $\beta_1$ & $\beta_2$ & $\beta_3$ \\',r'\midrule']
for label,frame in [('Short-panel pooled designs',short),('Longer-panel selected designs',long)]:
 lines.append(r'\multicolumn{7}{l}{\textit{'+label+r'}} \\')
 for _,r in frame.iterrows():
  cells=[str(int(r[c])) for c in ['K','T','lag']]+[f'{r[c]:.3f}' if pd.notna(r.get(c)) else '---' for c in ['phi','b1','b2','b3']]
  lines.append(' & '.join(cells)+r' \\')
 lines.append(r'\addlinespace')
lines+= [r'\bottomrule',r'\end{tabular}',r'\end{table}']
(root/'bai_comparison_table.tex').write_text('\n'.join(lines)+'\n')
