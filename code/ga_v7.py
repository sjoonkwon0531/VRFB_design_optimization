import sys; sys.path.insert(0,'code')
import numpy as np, pandas as pd, sjfig, matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from sjfig import PALETTE as PL
fig,(a,b,c)=sjfig.figure(200,90,1,3,text=10,tick=9.5,legend=9,gridspec_kw={"width_ratios":[1.15,1.0,1.0]})
fig.suptitle('At equal reliability the Li-ion/VRFB hybrid costs 4–11% more; reserve policy, not chemistry, sets reliability',fontsize=11.5,fontweight='bold',x=0.01,ha='left')
# a: equal reliability on 300 new realizations
names=['Li-ion 7 h, f = 0.6','Li-ion 2 h + 4 h partition','Hybrid 3 h + VRFB 4 h (0.5P)','Hybrid 2 h + VRFB 6 h (0.7P)']
npc=[822.1,839.4,872.5,910.8]; prem=[0,2.1,6.1,10.8]; col=[PL['key'],PL['green'],PL['contrast'],PL['orange']]
y=np.arange(4)[::-1]
a.barh(y,npc,color=col,height=0.6)
for yi,n,p in zip(y,npc,prem): a.text(n+8,yi,f'{n:.0f} M$'+('' if p==0 else f' (+{p:.1f}%)'),va='center',fontsize=9.5)
a.set_yticks(y); a.set_yticklabels(names); a.set_xlim(0,1250); a.set_xlabel('20-yr net present cost (M$), 300 new years')
a.text(1.0,1.02,'all four: zero unserved energy\nin 300 of 300 years',transform=a.transAxes,ha='right',va='bottom',fontsize=9,color=PL['green'])
# b: notice
v=[0,156.4,492.8]; lab=['6 h +\npre-charge','2 h','none']
b.bar(range(3),v,color=[PL['key'],PL['orange'],PL['contrast']],width=0.65)
for i,vi in enumerate(v): b.text(i,vi+10,f'{vi:.0f}',ha='center',fontsize=10,fontweight='bold')
b.set_xticks(range(3)); b.set_xticklabels(lab); b.set_xlabel('Notice before event'); b.set_ylabel('Unserved energy (MWh yr$^{-1}$)'); b.set_ylim(0,560)
b.text(0.5,360,'static reserve\nfloor: 0 MWh\nat +5–10% cost',ha='center',fontsize=9,bbox=dict(fc='#EEF2F6',ec='none'))
# c: break-even map
H=pd.read_csv('figdata_v7/levers.csv',index_col=0)
m=c.pcolormesh(np.arange(H.shape[1]+1),np.arange(H.shape[0]+1),H.values,cmap='RdBu',norm=TwoSlopeNorm(0,-100,80))
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        val=H.values[i,j]; c.text(j+0.5,i+0.5,f'{val:.0f}',ha='center',va='center',fontsize=7.5,color='white' if abs(val)>45 else PL['ink'])
c.set_xticks(np.arange(H.shape[1])+0.5); c.set_xticklabels([f'{float(v):g}' for v in H.columns]); c.set_yticks(np.arange(H.shape[0])+0.5); c.set_yticklabels([f'{v:g}' for v in H.index])
c.set_xlabel('Li-ion aging multiplier (×)'); c.set_ylabel('VRFB capital multiplier (×)')
c.text(1.04,0.98,'Hybrid − Li-ion (M$)\nblue: Li-ion cheaper\nred: hybrid cheaper\n\nParity, any one:\nVRFB capital ×0.52\nLi-ion capital ×1.44\nLi-ion aging ×1.42\n\nEvents to 12 h:\npremium narrows,\nno reversal',transform=c.transAxes,va='top',fontsize=8.8)
sjfig.label_panels(fig,[a,b,c]); sjfig.audit(fig)
fig.savefig('figures_v7/Graphical_abstract.png',dpi=300); fig.savefig('figures_v7/Graphical_abstract.pdf'); plt.close(fig)
