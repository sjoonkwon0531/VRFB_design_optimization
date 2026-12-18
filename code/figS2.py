import sys; sys.path.insert(0,'code')
import json, numpy as np, pandas as pd, sjfig
from sjfig import PALETTE as PL
d=pd.DataFrame(json.load(open('results_v7/g5_ratios_v7.json')))
print(len(d), (d.ENS>1e-6).sum(), d[d.ENS>1e-6].chiE.max(), d[d.ENS<=1e-6].chiE.min(), d.chiP.min(), d.chiR.replace(np.inf,np.nan).min())
day=d[(d.pv_mean>5)&(d.Edef_old>0)]; r=day.Edef/day.Edef_old; print(len(day), r.mean().round(3), r.min().round(3))
fig,(a,b,c)=sjfig.figure(190,64,1,3)
ok=d[d.ENS<=1e-6]; bad=d[d.ENS>1e-6]
a.scatter(ok.chiE,np.full(len(ok),0.01)*np.exp(np.random.default_rng(1).normal(0,0.15,len(ok))),s=5,color=PL['key'],alpha=0.5,lw=0,label=f'no unserved energy (n = {len(ok)})')
a.scatter(bad.chiE,bad.ENS,s=22,color=PL['contrast'],label=f'unserved energy (n = {len(bad)})')
a.axvline(1,ls='--',color=PL['ink'],lw=0.8); a.set_yscale('log'); a.set_xscale('log'); a.set_xlim(0.5,40); a.set_xlabel('Event energy ratio $\\chi_E$'); a.set_ylabel('Event unserved energy (MWh)'); a.legend(fontsize=8,loc='center right')
a.text(0.97,0.2,'zero plotted at 0.01',ha='right',transform=a.transAxes,fontsize=8,color=PL['baseline'])
b.scatter(day.Edef_old,day.Edef,s=6,color=PL['key'],alpha=0.6,lw=0); m=max(day.Edef_old.max(),day.Edef.max())
b.plot([0,m],[0,m],ls='--',color=PL['baseline'],lw=0.8); b.set_xlabel('Cap-on-PV form (MWh)'); b.set_ylabel('$E_{def}$ used here (MWh)')
cr=d.chiR.replace(np.inf,np.nan).dropna()
c.hist(np.log10(cr),bins=30,color=PL['green']); c.axvline(0,ls='--',color=PL['ink'],lw=0.8)
c.set_xlabel('log$_{10}$ $\\chi_R$ (shortfall form)'); c.set_ylabel('Events')
c.text(0.98,0.95,f'{d.chiR.isin([np.inf]).sum()} events without\nshortfall not shown',transform=c.transAxes,ha='right',va='top',fontsize=8)
sjfig.label_panels(fig,[a,b,c]); sjfig.audit(fig); sjfig.save(fig,'FigureS2','figures_v7')
