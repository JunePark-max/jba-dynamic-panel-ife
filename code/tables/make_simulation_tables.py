from pathlib import Path
import pandas as pd, numpy as np
from zipfile import ZipFile
REPO=Path(__file__).resolve().parents[2]
d=REPO/'results'/'simulation'/'summaries'; out=REPO/'tables'
k=pd.read_csv(d/'summary_k.csv'); l=pd.read_csv(d/'summary_lusu.csv'); i=pd.read_csv(d/'summary_infer.csv'); e=pd.read_csv(d/'summary_extra.csv')
keys=['K','rho','T']; methods=['IFE','MW','DCCEP','agLasso','post-agLasso','JBA']
params=['phi','b1','b2','b3']; labels=[r'$\phi$',r'$\beta_1$',r'$\beta_2$',r'$\beta_3$']
allk=pd.concat([k,l],ignore_index=True).set_index(keys+['method']).sort_index()
j=k[k.method=='JBA'].set_index(keys).sort_index(); m=k[k.method=='MW'].set_index(keys).sort_index()
rat=j[[x+'_rmse' for x in params]]/m[[x+'_rmse' for x in params]]
assert rat.count().sum()==64 and (rat.stack().dropna()<1).all()
assert i.groupby('variant').panels.sum().eq(16000).all()
assert e.groupby('method').panels.sum().eq(16000).all()
assert j.n.eq(800).all() and k[k.method=='DCCEP'].n.sum()==12000
def fmt(x,n=3): return f'{x:.{n}f}' if pd.notna(x) else '--'
def ran(x,n=1):
 x=x.dropna()
 return f'{min(x):.{n}f}--{max(x):.{n}f}' if len(x) else '--'
def tab(caption,label,cols,head,rows,note):
 return '\n'.join([r'\begin{table}[!htbp]',r'\centering',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\small',r'\setlength{\tabcolsep}{4pt}',r'\begin{tabular}{'+cols+'}',r'\toprule',head+r' \\',r'\midrule',*[' & '.join(str(x) for x in row)+r' \\' for row in rows],r'\bottomrule',r'\end{tabular}',r'\par\smallskip',r'\begin{minipage}{0.97\linewidth}\footnotesize '+note+r'\end{minipage}',r'\end{table}',''])
rows=[[key[0],fmt(key[1],1),key[2],*[fmt(r[x+'_rmse']) for x in params]] for key,r in rat.iterrows()]
t1=tab('Unadjusted point-estimate RMSE ratios: JBA relative to MW','tab:mc_ratio','rrrcccc',r'$K$ & $\rho$ & $T$ & $\phi$ & $\beta_1$ & $\beta_2$ & $\beta_3$',rows,'Ratios below one favor JBA. Each row pools 800 paired panels over $N$, persistence and feedback order; dashes indicate absent coefficients.')
rows=[]
for T in [10,20,50,100]:
 for a,label in zip(params,labels):
  vals=[allk.loc[(3,.5,T,z),a+'_rmse'] if (3,.5,T,z) in allk.index else np.nan for z in methods]
  rows.append([T,label,*[fmt(x,4) for x in vals]])
t2=tab('RMSE by method in the correlated three-regressor design','tab:mc_abs','rlrrrrrr',r'$T$ & Coeff. & IFE & MW & DCCEP & agLasso & post-agLasso & JBA',rows,r'$K=3$, $\rho=0.5$. DCCEP has insufficient residual degrees of freedom at $T=10$. The shrinkage-based columns are partial implementations. Full RMSE and bias tables for all designs are in the numerical companion.')
rows=[]
for T in [10,20,50,100]:
 for variant in ['baseline','joint']:
  x=i[(i['T']==T)&(i.variant==variant)]
  rows.append([T,variant,*[ran(100*x[a+'_coverage']) for a in params],ran(100*x.joint_coverage)])
t3=tab('JBA coverage across regressor dimensions and correlations (percent)','tab:mc_cov','rlccccc',r'$T$ & Variant & $\phi$ & $\beta_1$ & $\beta_2$ & $\beta_3$ & Joint',rows,r'Minimum--maximum across applicable $(K,\rho)$ cells, pooling 800 panels per cell. Nominal coverage is 95\%. The last column refers to the $(K+1)$-dimensional Wald region; the joint variant refers instead to the initial-state allocation modification.')
inf=pd.read_csv(REPO/'results'/'simulation'/'raw'/'results_infer.csv')
ix=inf.query("variant=='baseline' and status=='ok'").groupby(['K','rho','T','lag'])[['cover0','cover1','cover2','cover3','joint_cover']].mean().reset_index()
jba={lag:[ran(100*q[c]) for c in ['cover0','cover1','cover2','cover3','joint_cover']] for lag,q in ix.groupby('lag')}
rows=[]
for lag in [0,2]:
 for method in ['JBA','MW','IV2']:
  if method=='JBA': v=jba[lag]
  else:
   x=e[(e.lag==lag)&(e.method==method)]; v=[ran(100*x[a+'_coverage']) for a in params]+[ran(100*x.joint_coverage)]
  rows.append([lag,method,*v])
t4=tab(r'Comparative 95\% coverage by feedback order (percent)','tab:mc_comparative','rlccccc',r'$p_0$ & Method & $\phi$ & $\beta_1$ & $\beta_2$ & $\beta_3$ & Joint',rows,r'Ranges across $(K,\rho,T)$, pooling 400 panels per cell. JBA uses bias-adjusted baseline inference; all order-specific coefficient and joint ranges are computed from the archived replication-level results. IV2 is a study-specific implementation, with its exogenous-regressor instrument restrictions violated at $p_0=2$.')
for n,x in enumerate([t1,t2,t3,t4],1): (out/f'mc_table_{n}.tex').write_text(x)
f=[]
for metric in ['rmse','bias']:
 for a,label in zip(params,labels):
  rows=[]
  for key in j.index:
   if pd.isna(j.loc[key,a+'_'+metric]):continue
   vals=[allk.loc[(*key,z),a+'_'+metric] if (*key,z) in allk.index else np.nan for z in methods]
   rows.append([key[0],fmt(key[1],1),key[2],*[fmt(x,4) for x in vals]])
  f.append(tab(f'{label}: {metric.upper()} by estimator',f'tab:full_{metric}_{a}','rrr'+'r'*6,r'$K$ & $\rho$ & $T$ & IFE & MW & DCCEP & agLasso & post-agLasso & JBA',rows,'800 panels per cell. DCCEP unavailable at $T=10$; shrinkage estimators are partial implementations.'))
for variant in ['baseline','joint']:
 rows=[]
 for _,r in i[i.variant==variant].sort_values(keys).iterrows():
  rows.append([int(r.K),fmt(r.rho,1),int(r['T']),*[fmt(100*r[a+'_coverage'],1) for a in params],fmt(100*r.joint_coverage,1)])
 f.append(tab(f'JBA {variant} coverage (percent)',f'tab:full_cov_{variant}','rrrccccc',r'$K$ & $\rho$ & $T$ & $\phi$ & $\beta_1$ & $\beta_2$ & $\beta_3$ & Joint',rows,'Nominal 95\\%; 800 panels per row. Dashes indicate absent coefficients.'))
for lag in [0,2]:
 rows=[]
 for _,r in ix[ix.lag==lag].sort_values(keys).iterrows():
  rows.append([int(r.K),fmt(r.rho,1),int(r['T']),*[fmt(100*r[c],1) for c in ['cover0','cover1','cover2','cover3','joint_cover']]])
 f.append(tab(f'JBA baseline coverage; feedback order {lag} (percent)',f'tab:full_jba_order_{lag}','rrrccccc',r'$K$ & $\rho$ & $T$ & $\phi$ & $\beta_1$ & $\beta_2$ & $\beta_3$ & Joint',rows,'400 panels per row; direct calculation from raw baseline inference results.'))
 for method in ['MW','IV2']:
  rows=[]
  for _,r in e[(e.lag==lag)&(e.method==method)].sort_values(keys).iterrows():
   rows.append([int(r.K),fmt(r.rho,1),int(r['T']),*[fmt(100*r[a+'_coverage'],1) for a in params],fmt(100*r.joint_coverage,1)])
  f.append(tab(f'{method} coverage; feedback order {lag} (percent)',f'tab:full_extra_{method}_{lag}','rrrccccc',r'$K$ & $\rho$ & $T$ & $\phi$ & $\beta_1$ & $\beta_2$ & $\beta_3$ & Joint',rows,'400 panels per row. IV2 at order 2 violates the exogeneity condition used by the instruments.'))
(out/'simulation_numerical_companion.tex').write_text(r'''\documentclass[11pt]{article}
\usepackage[margin=0.85in]{geometry}
\usepackage{booktabs,amsmath}
\title{JBA: Numerical Monte Carlo Companion}
\author{June Park}
\date{December 2026}
\begin{document}
\maketitle
Tables report the supplied final simulation summaries for General-K Main 07. Each point-estimation and pooled JBA inference row represents 800 panels. Order-specific benchmark results pool 400 panels. Numbers are regenerated from the four supplied summary CSVs (replication-level outputs were not supplied). Raw JBA point estimates and JBA bias-adjusted inference centers are distinct. See the main manuscript for assumptions and interpretation.
'''+'\n\\clearpage\n'.join(f)+r'\end{document}')
print('64 ratios verified, tables written')
