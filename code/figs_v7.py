import sys; sys.path.insert(0,'code')
import pandas as pd, numpy as np, json, sjfig, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, BoundaryNorm
from sjfig import PALETTE as PL
D='figdata_v7/'; FIG='figures_v7'
# ---------------- Figure 2
s=[x.split(',') for x in open(D+'ds_small.txt').read().strip().split(';')]
ds=pd.DataFrame({'arch':[{'L':'Li-only','P':'Li+Li','H':'Li+VRFB'}[x[0][0]] for x in s],'E':[float(x[0][1:]) for x in s],'npc':[float(x[1]) for x in s],'crit':[x[2]=='1' for x in s]})
fr=pd.read_csv(D+'fresh300.csv').sort_values('npc')
col={'Li-only':PL['key'],'Li+Li':PL['green'],'Li+VRFB':PL['contrast']}
fig,(a,b)=sjfig.figure(190,80,1,2,gridspec_kw={"width_ratios":[1.15,1]})
off={'Li-only':-0.17,'Li+Li':0.0,'Li+VRFB':0.17}
for arch in ['Li-only','Li+Li','Li+VRFB']:
    g=ds[ds.arch==arch]; ok=g[g.crit]; bad=g[~g.crit]
    a.scatter(ok.E+off[arch],ok.npc,s=11,color=col[arch],alpha=0.8,lw=0,label=f'{arch}: {len(ok)} of {len(g)} meet criterion')
    a.scatter(bad.E+off[arch],bad.npc,s=18,facecolors='none',edgecolors=col[arch],lw=0.9)
a.scatter([],[],s=18,facecolors='none',edgecolors=PL['ink'],lw=0.9,label='fails criterion (open)')
a.set_xlabel('Installed energy (h at rated load $\\it{P}$)'); a.set_ylabel('Net present cost, 20 yr (M$)'); a.legend(loc='upper left',handletextpad=0.2); a.set_xticks(range(5,11))
lab=fr.name.str.replace('@',' @'); y=np.arange(len(fr))
cc=[PL['green'] if n.startswith('LiLi') else PL['key'] if n.startswith('Li') else PL['contrast'] for n in fr.name]
b.errorbar(fr.npc,y,xerr=fr.sd,fmt='none',ecolor=PL['baseline'],lw=0.8,capsize=2); b.scatter(fr.npc,y,c=cc,s=24,zorder=3)
for yi,(n,f,p,sd) in enumerate(zip(fr.npc,fr.fail_real,fr.prem,fr.sd)):
    b.text(n+sd+3,yi,f'{f}/300 fail, {p:+.1f}%',va='center',fontsize=8.5,color=PL['contrast'] if f else PL['ink'])
b.set_yticks(y); b.set_yticklabels(lab); b.invert_yaxis(); b.set_xlabel('Net present cost, seeds 40–339 (M$)'); b.set_xlim(800,965); b.set_xticks([800,850,900,950])
sjfig.label_panels(fig,[a,b]); sjfig.audit(fig); sjfig.save(fig,'Figure2',FIG)
# ---------------- Figure 3
AA=pd.read_csv(D+'s7a.csv').set_index('cond')
D9=list(AA.columns)
DL=['Li 5 h f0.8','Li 7 h f0.5','Li 7 h f0.6','Li 2+4 h','H 3+3 f0.8','H 3+3 f0.9','H 2+4 @0.7','H 3+4 @0.5','H 2+6 @0.7']
CO=[('12 events/yr','12 events yr⁻¹'),('24 events/yr','24 events yr⁻¹'),('52 events/yr','52 events yr⁻¹'),('consecutive-day events','Consecutive days'),('long events 5-6 h','Long events 5–6 h'),
    ('EOL SOH 0.8','SOH 0.8'),('SOH 0.8 + Li-ion round-trip 0.86','SOH 0.8 + η 0.86'),('PV output x0.5 (low-PV year)','PV × 0.5'),('deeper cap 0.20','Cap 0.20'),('import limit 1.1P','Interconnection 1.1P'),('import limit 1.0P','Interconnection 1.0P'),('import limit 1.0P + consecutive','1.0P + consecutive'),
    ('notice U(2,6) h','Notice U(2, 6) h'),('notice U(0,6) h','Notice U(0, 6) h'),('lead 2 h','Notice 2 h'),('no pre-charge (lead 0)','No pre-charge'),('8 in-window + 2 unannounced any-time','2 unannounced'),('combined: SOH 0.8 + long + lead 2 h','SOH 0.8 + long + 2 h'),
    ('held-out base, static floor','Static: base'),('lead 2 h + static floor','Static: notice 2 h'),('no notice + static floor','Static: no notice'),('8 in-window + 2 unannounced, static floor','Static: 2 unannounced')]
M=AA.loc[[c for c,_ in CO],D9].values
bounds=[0,1e-6,1,3,10,30,100,300,1000]
cmap=mpl.colors.ListedColormap(['#F2F2F2']+list(plt.cm.YlOrRd(np.linspace(0.12,0.95,7)))); norm=BoundaryNorm(bounds,cmap.N)
fig,(a,b)=sjfig.figure(190,118,1,2,gridspec_kw={"width_ratios":[1.55,1]})
im=a.pcolormesh(np.arange(len(D9)+1),np.arange(len(CO)+1),M,cmap=cmap,norm=norm,edgecolors='white',lw=0.5)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        v=M[i,j]
        if v>0: a.text(j+0.5,i+0.5,f'{v:.0f}' if v>=10 else f'{v:.1f}',ha='center',va='center',fontsize=7,color='white' if v>=100 else PL['ink'])
a.set_xticks(np.arange(len(D9))+0.5); a.set_xticklabels(DL,rotation=50,ha='right',rotation_mode='anchor',fontsize=8.5)
a.set_yticks(np.arange(len(CO))+0.5); a.set_yticklabels([l for _,l in CO],fontsize=8.5); a.invert_yaxis()
for yb in [5,12,18]: a.axhline(yb,color=PL['ink'],lw=0.8)
a.tick_params(length=0)
cb=fig.colorbar(im,ax=a,pad=0.02,fraction=0.04,ticks=[0.5e-6,0.5,2,6.5,20,65,200,650]); cb.ax.set_yticklabels(['0','<1','1–3','3–10','10–30','30–100','100–300','>300'],fontsize=8); cb.set_label('EENS (MWh yr⁻¹)')
pre=[813.6,815.6,820.0,838.2,852.8,854.0,865.4,872.4,909.2]; st=[894.2,861.7,881.9,902.3,892.8,901.2,912.2,925.0,954.7]
y=np.arange(len(D9))
for yi,(p,s_) in enumerate(zip(pre,st)):
    b.plot([p,s_],[yi,yi],color=PL['baseline'],lw=1); b.text(s_+4,yi,f'+{(s_/p-1)*100:.1f}%',va='center',fontsize=8)
b.scatter(pre,y,color=PL['key'],s=24,zorder=3,label='Pre-charge, 6 h notice'); b.scatter(st,y,facecolors='white',edgecolors=PL['contrast'],s=24,lw=1.2,zorder=3,label='Static floor')
b.set_yticks(y); b.set_yticklabels(DL,fontsize=8.5); b.invert_yaxis(); b.set_xlabel('Net present cost, seeds 5–9 (M$)'); b.set_xlim(800,1000); b.set_xticks([800,850,900,950,1000])
b.legend(loc='upper center',bbox_to_anchor=(0.5,-0.13),ncol=2,fontsize=8)
sjfig.label_panels(fig,[a,b]); sjfig.audit(fig); sjfig.save(fig,'Figure3',FIG)
# ---------------- Figure 5
th=pd.read_csv(D+'thermal.csv').melt(id_vars=['name','clim'],var_name='T',value_name='npc'); th['T']=th['T'].astype(float)
qq=pd.read_csv(D+'cooling.csv')
LI,HY,LL,H26='Li7h f0.6','H3+4@0.5 f0.5/0.9','LiLi2+4@0.7 f0.5/0.8','H2+6@0.7 f0.5/0.8'
nm={LI:'Li-ion 7 h, f = 0.6',LL:'Li-ion 2 h + 4 h partition',HY:'Hybrid 3 h + 4 h (0.5P)',H26:'Hybrid 2 h + 6 h (0.7P)'}
cl={LI:PL['key'],LL:PL['green'],HY:PL['contrast'],H26:PL['orange']}
cls=['Sweden (Uppsala)','Virginia (PJM)','Japan (Tokyo)','Saudi (NEOM)','India (Hyderabad)','Singapore']; short=['Uppsala','Sterling','Tokyo','NEOM','Hyderabad','Singapore']
fig,(a,b,c)=sjfig.figure(190,72,1,3,gridspec_kw={"width_ratios":[1.1,1.15,1]})
s5=th[th.clim=='Virginia (PJM)']
for n in [LI,LL,HY,H26]:
    g=s5[s5.name==n].sort_values('T'); a.plot(g['T'],g.npc,'-o',color=cl[n],label=nm[n],ms=3.5)
a.set_xlabel('Container set-point (°C)'); a.set_ylabel('Net present cost (M$)'); a.set_xticks([15,20,25,30,35]); a.legend(loc='lower right',fontsize=8); a.set_ylim(700,940)
x=np.arange(len(cls)); w=0.2
for k,(n,T,hatch) in enumerate([(HY,25.0,''),(HY,15.0,'///'),(H26,25.0,''),(H26,15.0,'///')]):
    v=[(th[(th.name==n)&(th.clim==c_)&(th['T']==T)].npc.iloc[0]/th[(th.name==LI)&(th.clim==c_)&(th['T']==T)].npc.iloc[0]-1)*100 for c_ in cls]
    b.bar(x+(k-1.5)*w,v,w,color=cl[n] if not hatch else 'white',edgecolor=cl[n],hatch=hatch,lw=0.7,label=f"{'3 h + 4 h' if n==HY else '2 h + 6 h'}, {int(T)} °C")
b.set_xticks(x); b.set_xticklabels(short,rotation=40,ha='right',rotation_mode='anchor'); b.set_ylabel('Hybrid premium over Li-ion (%)'); b.legend(ncol=2,loc='upper left',fontsize=8,columnspacing=0.8); b.set_ylim(0,24)
for (n,cn),g in qq.groupby(['name','clim']):
    g=g.sort_values('q'); c.plot(g.q,g.pct,'-o' if cn.startswith('Virginia') else '--s',color=cl[n],ms=3.5,label=f"{'Li-ion 7 h' if n==LI else 'Hybrid 3 h + 4 h'}, {'Sterling' if cn.startswith('Virginia') else 'NEOM'}")
c.axhline(0,color=PL['baseline'],lw=0.6); c.set_xlabel('Cooling capacity (kW$_{th}$ per MWh)'); c.set_ylabel('Cost increase vs unlimited cooling (%)'); c.legend(fontsize=8); c.set_xticks([1,2,2.5,5]); c.set_xticklabels(['1','2','2.5','5'])
sjfig.label_panels(fig,[a,b,c]); sjfig.audit(fig); sjfig.save(fig,'Figure5',FIG)
# ---------------- Figure 6
H=pd.read_csv(D+'levers.csv',index_col=0)
S_={'chi_sim':{'threshold':1.207,'heldout':dict(n=4800,acc=96.42,TP=2855,FP=144,FN=28,TN=1773),'climate':{'heldout':dict(n=9600,acc=96.5,TP=5825,FP=318,FN=18,TN=3439)}},
    'chi_proxy':{'threshold':1.362,'heldout':dict(n=4800,acc=95.35,TP=2806,FP=146,FN=77,TN=1771),'climate':{'heldout':dict(n=9600,acc=95.18,TP=5642,FP=262,FN=201,TN=3495)}}}
t=[x.split(',') for x in open(D+'chiT_sub.txt').read().strip().split(';')]
rr=pd.DataFrame({'seed':[int(x[0]) for x in t],'chi':[float(x[1]) for x in t],'d':[float(x[2]) for x in t]})
fig,(a,b,c)=sjfig.figure(190,70,1,3,gridspec_kw={"width_ratios":[1.15,1.1,0.85]})
m=a.pcolormesh(np.arange(H.shape[1]+1),np.arange(H.shape[0]+1),H.values,cmap='RdBu_r',norm=TwoSlopeNorm(0,-100,80))
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        v=H.values[i,j]; a.text(j+0.5,i+0.5,f'{v:.0f}',ha='center',va='center',fontsize=7.5,color='white' if abs(v)>45 else PL['ink'])
a.set_xticks(np.arange(H.shape[1])+0.5); a.set_xticklabels([f'{float(v):g}' for v in H.columns]); a.set_yticks(np.arange(H.shape[0])+0.5); a.set_yticklabels([f'{v:g}' for v in H.index])
a.set_xlabel('Li-ion aging multiplier'); a.set_ylabel('VRFB capital multiplier')
cb=fig.colorbar(m,ax=a,pad=0.02,fraction=0.05); cb.set_label('Hybrid − Li-ion (M$)')
tr=rr[rr.seed<2]; ho=rr[rr.seed==2]
b.scatter(tr.chi,tr.d,s=5,color=PL['baseline'],alpha=0.5,lw=0,label='training realizations')
b.scatter(ho.chi,ho.d,s=5,color=PL['contrast'],alpha=0.7,lw=0,label='held-out realization')
b.axvline(1.362,ls='--',color=PL['ink'],lw=0.9); b.axvline(1,ls=':',color=PL['ink'],lw=0.9); b.axhline(0,color=PL['ink'],lw=0.5)
b.text(1.362*1.03,-300,'1.36',fontsize=8); b.text(0.78,-300,'1',fontsize=8)
b.set_xlabel('Prospective proxy $\\chi_T^{proxy}$'); b.set_ylabel('Hybrid − Li-ion (M$)'); b.legend(loc='upper right',markerscale=2.5,fontsize=8)
def wil(k,n,z=1.96):
    p=k/n; d=1+z*z/n; cen=(p+z*z/(2*n))/d; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return cen-h,cen+h
for k,(key,kind) in enumerate([('chi_sim','heldout'),('chi_sim','climate'),('chi_proxy','heldout'),('chi_proxy','climate')]):
    r=S_[key]['heldout'] if kind=='heldout' else S_[key]['climate']['heldout']
    acc=r['acc']; lo,hi=wil(r['TP']+r['TN'],r['n'])
    c.bar(k,acc,0.6,color=PL['key'] if key=='chi_sim' else PL['contrast'],alpha=1 if kind=='heldout' else 0.55,yerr=[[acc-lo*100],[hi*100-acc]],capsize=2,ecolor=PL['ink'])
    c.text(k,acc+0.6,f"{acc:.1f}\nFP {r['FP']}",ha='center',va='bottom',fontsize=8)
c.set_xticks(range(4)); c.set_xticklabels(['sim\nrealiz.','sim\nclimate','proxy\nrealiz.','proxy\nclimate']); c.set_ylim(85,100); c.set_ylabel('Held-out accuracy (%)')
sjfig.label_panels(fig,[a,b,c]); sjfig.audit(fig); sjfig.save(fig,'Figure6',FIG)
