"""Generate empirical tables from the supplied frozen result CSVs."""
from pathlib import Path
import pandas as pd
REPO=Path(__file__).resolve().parents[2]
D=REPO/'results'/'empirical'
P=REPO/'tables'
e=pd.read_csv(D/'estimates.csv')
d=pd.read_csv(D/'diagnostics.csv')
f=pd.read_csv(D/'feedback_strength.csv')
c=pd.read_csv(D/'ic2.csv')
s=e.query("sample=='common' and r==8")
method=[('JBA_center_baseline','JBA'),('IFE','IFE'),('MW','MW'),('IV2','IV2'),('DCCEP','DCCEP'),('agLasso','agLasso'),('post-agLasso','post-agLasso')]
cols=['phi','beta_price_exp','beta_production_exp','beta_order_books']
def val(row,x):
    if x not in row or pd.isna(row[x]): return '---'
    cov=row.get(x+'_se',float('nan'))
    return f'{row[x]:.4f}'+(f' ({cov:.4f})' if pd.notna(cov) else '')
def write(name,lines): (P/name).write_text('\n'.join(lines)+'\n')
lines=[r'\begin{table}[!htbp]',r'\centering\small',r'\caption{Common-sample estimates at the selected factor rank $r=8$.}\label{tab:emp_est}',r'\begin{tabular}{lrrrr}',r'\toprule',r'Estimator & $\phi$ & $\beta_1$ & $\beta_2$ & $\beta_3$ \\',r'\midrule']
for k in [1,2,3]:
    lines += [rf'\multicolumn{{5}}{{l}}{{\textit{{$K={k}$}}}} \\']
    for m,l in method:
        r=s[(s.K==k)&(s.method==m)].iloc[0]
        lines += [' & '.join([l]+[val(r,x) for x in cols])+r' \\']
    if k<3: lines += [r'\addlinespace']
lines += [r'\bottomrule',r'\end{tabular}',r'\vspace{2pt}',r'\begin{minipage}{0.96\linewidth}\footnotesize',r'Notes: JBA is the bias-adjusted center with the baseline row covariance. Parentheses report model-based standard errors where implemented, not validated confidence statements under misspecification. DCCEP uses 63 periods; the others use 67. Lu--Su-style implementations are partial (see text). Dashes denote absent regressors.',r'\end{minipage}',r'\end{table}']
write('emp_table_1.tex',lines)
lines=[r'\begin{table}[!htbp]',r'\centering\small',r'\caption{Rank sensitivity of the unadjusted JBA estimates.}\label{tab:emp_rank}',r'\begin{tabular}{crrrr}',r'\toprule',r'$K$ & $\phi$ & $\beta_1$ & $\beta_2$ & $\beta_3$ \\',r'\midrule']
for k in [1,2,3]:
    t=e.query("sample=='common' and method=='JBA' and K==@k and 6<=r<=12")
    def span(x):
        a=t[x].dropna()
        return '---' if a.empty else f'{a.min():.4f} to {a.max():.4f}'
    lines += [' & '.join([str(k)]+[span(x) for x in cols])+r' \\']
lines += [r'\bottomrule',r'\end{tabular}',r'\vspace{2pt}',r'\begin{minipage}{0.96\linewidth}\footnotesize Notes: Ranges across $r=6,\ldots,12$, not confidence intervals.\end{minipage}',r'\end{table}']
write('emp_table_2.tex',lines)
r=d.query("sample=='common' and K==3 and r==8 and method=='JBA'").iloc[0]
a=f.query("sample=='common' and K==3 and r==8 and largest_weight==True").iloc[0]
lines=[r'\begin{table}[!htbp]',r'\centering\small',r'\caption{Descriptive auxiliary-equation checks, $K=3$, $r=8$.}\label{tab:emp_diag}',r'\begin{tabular}{lrrrr}',r'\toprule',r'Regressor & Feedback share (\%) & Residual AC(1) & $\widehat\kappa$ & clustered $t$ \\',r'\midrule']
for k,l in enumerate(['Price expectations','Production expectations','Order books'],1):
    lines += [f'{l} & {100*a[f"x{k}_q_gamma"]:.2f} & {r[f"x{k}_vac1"]:.3f} & {r[f"x{k}_kappa"]:.3f} & {r[f"x{k}_kappa_t"]:.2f} '+r'\\']
lines += [r'\bottomrule',r'\end{tabular}',r'\vspace{2pt}',r'\begin{minipage}{0.96\linewidth}\footnotesize Notes: Feedback shares use fitted order two (largest averaging weight); AC(1) and $\kappa$ are calculated from plug-in residuals. These checks are descriptive, not the formal matrix diagnostic in Section~\ref{sec:diagnostic}.\end{minipage}',r'\end{table}']
write('emp_table_3.tex',lines)
