import sys; sys.path.insert(0,'code')
import pandas as pd, numpy as np, sjfig, matplotlib.pyplot as plt
from sjfig import PALETTE as PL
fr=pd.read_csv('results_v7/R3-4_duration_frontier_training_v7.csv')
fig,(a,b)=sjfig.figure(190,76,1,2,gridspec_kw={"width_ratios":[1.3,1]})
col={'Li-only':PL['key'],'Li+Li':PL['green'],'Li+VRFB':PL['contrast']}
ls={'precharge':('-','o'),'static':('--','s'),'reserve-only':(':','^')}
lab={'Li-only':'Li-ion','Li+Li':'Partition','Li+VRFB':'Hybrid'}
for (arch,mode),g in fr.groupby(['arch','mode']):
    g=g.sort_values('D'); ok=g[g.npc.notna()]
    l,m=ls[mode]; a.plot(ok.D,ok.npc,ls=l,marker=m,color=col[arch],ms=4,label=f"{lab[arch]}, {mode.replace('precharge','pre-charge')}")
a.set_xlabel('Event duration (h)'); a.set_ylabel('Least net present cost, zero EENS (M$)'); a.set_xticks([8,10,12])
a.legend(ncol=2,fontsize=7.8,loc='upper left',columnspacing=0.8,handlelength=2.2); a.set_xlim(7.6,12.4); a.set_ylim(800,1080)
pc=fr[fr['mode']=='precharge'].copy(); pc['best']=np.where(pc.npc.notna(),0.0,pc.min_EENS_if_none)
x=np.array([8,10,12]); w=0.5
for k,arch in enumerate(['Li-only','Li+Li','Li+VRFB']):
    v=[pc[(pc.arch==arch)&(pc.D==d)].best.iloc[0] for d in x]
    b.bar(x+(k-1)*w,v,w,color=col[arch],label=lab[arch])
    for xi,vi in zip(x+(k-1)*w,v): b.text(xi,vi+0.8,f'{vi:.2f}' if vi else '0',ha='center',va='bottom',fontsize=8)
b.set_xticks(x); b.set_xlabel('Event duration (h)'); b.set_ylabel('Lowest worst-case EENS (MWh yr$^{-1}$)'); b.legend(loc='upper left'); b.set_ylim(0,38)
sjfig.label_panels(fig,[a,b]); sjfig.audit(fig); sjfig.save(fig,'Figure4','figures_v7')
