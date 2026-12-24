"""Figure for the README: distance of short-window estimates from the full-sample benchmark, K=1."""
import json; from pathlib import Path; import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent; C=dict(JBA='#257de0',MW='#f47230',DCCEP='#00b894'); L=dict(JBA='JBA',MW='Bias-corrected IFE (Moon–Weidner)',DCCEP='Dynamic CCE'); INK,INK2='#191919','#666666'; plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':INK})
fig,ax=plt.subplots(1,2,figsize=(9.6,4.3),gridspec_kw=dict(wspace=.12),sharey=True)
D={p:json.load(open(H.parent/'volume'/'results'/f'{p}_windows.json')) for p in('earlier','later')}; X=[('earlier','confirmation','2013–18\nsample A'),('earlier','exploration','2013–18\nsample B'),('later','confirmation','2018–23\nsample A'),('later','exploration','2018–23\nsample B')]
for a,T in zip(ax,(42,21)):
    for i,(p,h,_) in enumerate(X):
        b=[q['MW'] for q in D[p]['benchmark'] if (q['half'],q['K'])==(h,1)][0][0]
        for j,m in enumerate(C):
            v=np.sqrt(np.mean([(z[m][0]-b)**2 for z in D[p]['windows'] if (z['half'],z['K'],z['T0'])==(h,1,T)])); x=i+(j-1)*.25; a.bar(x,v,.22,color=C[m],label=L[m] if i==0 else None); a.text(x,v+.007,f'{v:.2f}',ha='center',va='bottom',fontsize=8,color=INK2)
    a.set_title(f'{T}-week windows',fontsize=11,loc='left',color=INK); a.set_xticks(range(4),[q[2] for q in X],color=INK2,fontsize=9); a.set_axisbelow(True); a.grid(axis='y',color='#e6e6e6',lw=.8); a.tick_params(length=0,colors=INK2); [a.spines[s].set_visible(False) for s in('top','right','left')]; a.spines['bottom'].set_color('#bdbdbd')
ax[0].set_ylabel('RMS distance from the 169-week estimate',color=INK2); fig.legend(*ax[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.06,.90),ncol=3,frameon=False,fontsize=9.5)
fig.suptitle('Persistence of weekly trading volume: short-window estimates against the long sample',x=.07,y=.985,ha='left',fontsize=12.5,fontweight='bold'); fig.subplots_adjust(left=.075,right=.99,top=.77,bottom=.13); fig.savefig(H/'short_windows.png',dpi=170,facecolor='white')
