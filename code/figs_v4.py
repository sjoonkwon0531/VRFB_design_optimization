"""v4 main-text and SI figures from g1/g2/g3/g5 results. Also writes figure-level CSVs to figdata/."""
import numpy as np, json, collections, os, csv
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import figstyle; figstyle.apply(12); plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110})
RED2,BLUE2,GREEN2='#D62728','#00A6D6','#2CA02C'
def lab(a,t): a.text(-0.14,1.04,t,transform=a.transAxes,fontsize=17.6,fontweight='bold',va='bottom',ha='left')
NAVY,TEAL,AMBER,GREEN,RED,GRAY,PURP='#12324A','#1C7293','#D98324','#3E7C59','#B5443B','#7A7A7A','#6B4C9A'
COL={'Li-only':NAVY,'Li+Li':AMBER,'Li+VRFB':TEAL}
os.makedirs('figures_v4',exist_ok=True); os.makedirs('figdata',exist_ok=True)
def wcsv(name,header,rows):
    with open(f'figdata/{name}.csv','w',newline='') as f: w=csv.writer(f); w.writerow(header); w.writerows(rows)
# ---------------- Fig 2: fair comparison ----------------
R=json.load(open('g1_results.json')); by=collections.defaultdict(list)
for r in R: by[(r['arch'],r['design'],r['policy'],r['alloc'])].append(r)
pts=[]
for k,v in by.items():
    if len(v)<5: continue
    pts.append(dict(arch=k[0],design=k[1],policy=k[2],alloc=k[3],npv=np.mean([x['npv'] for x in v]),Emax=max(x['EENS'] for x in v),Emean=np.mean([x['EENS'] for x in v])))
wcsv('Fig2a_designs',['arch','design','policy','alloc','NPV_mean_M','EENS_max','EENS_mean'],[[p['arch'],p['design'],p['policy'],p['alloc'],f"{p['npv']:.2f}",f"{p['Emax']:.3f}",f"{p['Emean']:.3f}"] for p in pts])
fig,axs=plt.subplots(1,3,figsize=(13,4.4)); fig.subplots_adjust(wspace=0.36,left=0.07,right=0.98,bottom=0.17,top=0.9)
ax=axs[0]
for arch in ['Li-only','Li+Li','Li+VRFB']:
    pp=[p for p in pts if p['arch']==arch]
    ax.scatter([max(p['Emax'],0.05) for p in pp],[p['npv'] for p in pp],s=[(28 if p['policy']=='precharge' else 14) for p in pp],c=COL[arch],alpha=0.7,label=arch,marker=['o','s','^'][['Li-only','Li+Li','Li+VRFB'].index(arch)],edgecolor='none')
ax.set_xscale('log'); ax.axvline(1,color=GRAY,ls='--',lw=0.8); ax.text(1.15,ax.get_ylim()[0]+5,'EENS_max = 1 MWh yr⁻¹',fontsize=10.1,color=GRAY,rotation=90,va='bottom')
sel={'Li-only':'Li7h f0.5','Li+Li':'LiLi2+6@0.7 f0.5/0.5','Li+VRFB':'H2+6@0.5 f0.5/0.8'}
for arch,dn in sel.items():
    p=[p for p in pts if p['design']==dn and p['policy']=='precharge' and p['alloc']=='split'][0]
    ax.annotate(f"{dn}\n{p['npv']:.0f} M$",(max(p['Emax'],0.05),p['npv']),xytext=(8,-4),textcoords='offset points',fontsize=9.7,color=COL[arch])
ax.set_xlabel('Worst-realization EENS (MWh yr⁻¹, floor 0.05)'); ax.set_ylabel('20-yr NPC (M$, mean of 5 realizations)'); ax.legend(frameon=False,fontsize=10.8,loc='upper right')
lab(ax,'a')
ax=axs[1]
for h,ls,cc in [(7,'-',RED2),(8,'--',BLUE2),(9,':',GREEN2)]:
    fs=[0.3,0.4,0.5,0.6,0.7,0.8]; E=[]; Nv=[]
    for f in fs:
        v=by[('Li-only',f'Li{h}h f{f}','precharge','split')]; E.append(max(x['EENS'] for x in v)); Nv.append(np.mean([x['npv'] for x in v]))
    ax.plot(fs,[max(e,0.05) for e in E],ls=ls,marker='o',color=cc,label=f'Li-ion {h} h')
    wcsv(f'Fig2b_Li{h}h_fsweep',['f','EENS_max','NPV_mean'],[[f,f"{e:.3f}",f"{n:.2f}"] for f,e,n in zip(fs,E,Nv)])
ax.set_yscale('log'); ax.set_xlabel('Protected reserve fraction f (fraction of Li-ion energy, –)'); ax.set_ylabel('Worst-realization EENS (MWh yr⁻¹, floor 0.05)'); ax.legend(frameon=False,fontsize=10.8,loc='upper right')
lab(ax,'b'); ax.axhline(1,color=GRAY,ls='--',lw=0.8); ax.text(0.79,1.25,'selection criterion\nEENS ≤ 1 MWh yr⁻¹',fontsize=9.7,color=GRAY,va='bottom',ha='right')
ax=axs[2]
labs=['Li-only\n7 h\nf 0.5','Li-only\n7 h\nf 0.6','Li+Li\n2+6 h\nf 0.5/0.5','Li+VRFB\n2+6 h, 0.5P\nf 0.5/0.8','Li+VRFB\n2+6 h, 0.7P\nf 0.5/0.8']; keys=[('Li-only','Li7h f0.5'),('Li-only','Li7h f0.6'),('Li+Li','LiLi2+6@0.7 f0.5/0.5'),('Li+VRFB','H2+6@0.5 f0.5/0.8'),('Li+VRFB','H2+6@0.7 f0.5/0.8')]
vals=[];errs=[]
for a,dn in keys:
    v=by[(a,dn,'precharge','split')]; vals.append(np.mean([x['npv'] for x in v])); errs.append(np.std([x['npv'] for x in v]))
bars=ax.bar(range(5),vals,yerr=errs,color=[COL[a] for a,_ in keys],capsize=3,width=0.65)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=COL['Li-only'],label='Li-ion only'),Patch(color=COL['Li+Li'],label='Li-ion / Li-ion partition'),Patch(color=COL['Li+VRFB'],label='Li-ion / VRFB hybrid')],frameon=False,fontsize=10.1,loc='upper left')
for i,v in enumerate(vals): ax.text(i,v+8,f'{v:.0f}',ha='center',fontsize=10.8)
ax.set_xticks(range(5)); ax.set_xticklabels(labs,fontsize=9.2); ax.set_ylabel('20-yr NPC (M$, mean ± s.d. of 5 realizations)'); ax.set_ylim(700,1000)
lab(ax,'c')
wcsv('Fig2c_selected',['arch','design','NPV_mean','NPV_sd'],[[a,d,f'{v:.2f}',f'{e:.2f}'] for (a,d),v,e in zip(keys,vals,errs)])
plt.savefig('figures_v4/Fig2_fair_comparison.png',dpi=250,facecolor='white'); plt.savefig('submission/Figure2.png',dpi=300,facecolor='white'); plt.savefig('submission/hires/Figure2.pdf',facecolor='white'); plt.savefig('submission/hires/Figure2_600dpi.png',dpi=600,facecolor='white'); plt.close()
# ---------------- Fig 3: held-out & stress ----------------
R2=json.load(open('g2_results.json'))
conds=['held-out base','consecutive-day events','long events 5-6 h','12 events/yr','deeper cap 0.20','import limit 1.1P','EOL SOH 0.8','lead 2 h','no pre-charge (lead 0)','combined: SOH 0.8 + long + lead 2 h','held-out base, static floor','lead 2 h + static floor','no notice + static floor']
des=['Li-only Li7h f0.5','Li-only Li7h f0.6','Li-only Li8h f0.5','Li+Li 2+6@0.7 f0.5/0.5','Li+VRFB 2+6@0.5 f0.5/0.8','Li+VRFB 2+6@0.7 f0.5/0.8']
M=np.zeros((len(conds),len(des))); W=np.zeros_like(M); NF=np.zeros_like(M); NE=np.zeros_like(M)
for i,c in enumerate(conds):
    for j,d in enumerate(des):
        rr=[r for r in R2 if r['cond']==c and r['design']==d]; M[i,j]=np.mean([r['EENS'] for r in rr]); W[i,j]=max(r['worst'] for r in rr); NF[i,j]=sum(r['n_fail1'] for r in rr); NE[i,j]=sum(r['n_ev'] for r in rr)
wcsv('Fig3_heldout',['condition','design','EENS_mean','worst_event_MWh','events_ENS_gt1','events_total'],[[c,d,f'{M[i,j]:.3f}',f'{W[i,j]:.3f}',int(NF[i,j]),int(NE[i,j])] for i,c in enumerate(conds) for j,d in enumerate(des)])
fig,axs=plt.subplots(1,2,figsize=(13.5,5.2),gridspec_kw=dict(width_ratios=[1.7,1])); fig.subplots_adjust(left=0.22,right=0.98,bottom=0.17,top=0.92,wspace=0.42)
ax=axs[0]; im=ax.imshow(np.log10(M+0.1),cmap='YlOrRd',aspect='auto',vmin=-1,vmax=3)
for i in range(len(conds)):
    for j in range(len(des)): ax.text(j,i,('0' if M[i,j]<1e-6 else f'{M[i,j]:.1f}'),ha='center',va='center',fontsize=10.1,color=('white' if M[i,j]>100 else 'black'))
ax.set_xticks(range(len(des))); ax.set_xticklabels(['Li-only\n7 h f0.5','Li-only\n7 h f0.6','Li-only\n8 h f0.5','Li+Li\n2+6 h\nf0.5/0.5','Li+VRFB\n2+6 h 0.5P\nf0.5/0.8','Li+VRFB\n2+6 h 0.7P\nf0.5/0.8'],fontsize=10.1); ax.set_yticks(range(len(conds))); ax.set_yticklabels([c.replace('combined: SOH 0.8 + long + lead 2 h','SOH 0.8 + long + lead 2 h') for c in conds],fontsize=10.8)
ax.text(-0.475,1.04,'a',transform=ax.transAxes,fontsize=17.6,fontweight='bold',va='bottom',ha='left')
# group brackets on the left (base / stress / policy)
groups=[('base',0,0),('stress conditions\n(environment)',1,9),('policy variants\n(static floor)',10,12)]
for name,i0,i1 in groups:
    y0,y1=i0-0.45,i1+0.45; xb=-0.455
    ax.plot([xb,xb],[y0,y1],color='black',lw=1.0,clip_on=False,transform=ax.get_yaxis_transform())
    ax.plot([xb,xb+0.02],[y0,y0],color='black',lw=1.0,clip_on=False,transform=ax.get_yaxis_transform()); ax.plot([xb,xb+0.02],[y1,y1],color='black',lw=1.0,clip_on=False,transform=ax.get_yaxis_transform())
    ax.text(xb-0.03,(y0+y1)/2,name,rotation=90,ha='right',va='center',fontsize=10.8,transform=ax.get_yaxis_transform(),clip_on=False)
# colour bar
cb=fig.colorbar(im,ax=ax,fraction=0.035,pad=0.02,ticks=[-1,0,1,2,3]); cb.ax.set_yticklabels(['0','1','10','100','1000']); cb.set_label('Expected unserved energy (MWh yr⁻¹, log scale)',fontsize=10.8)
cb.ax.text(0.5,1.02,f'max {M.max():.0f}',transform=cb.ax.transAxes,ha='center',va='bottom',fontsize=9.5); cb.ax.text(0.5,-0.02,f'min {M.min():.0f}',transform=cb.ax.transAxes,ha='center',va='top',fontsize=9.5)
cb.ax.tick_params(labelsize=9.5)
ax=axs[1]
for j,d in enumerate(des):
    pc=np.mean([r['npv'] for r in R2 if r['cond']=='held-out base' and r['design']==d]); st=np.mean([r['npv'] for r in R2 if r['cond']=='held-out base, static floor' and r['design']==d])
    ax.bar(j-0.18,pc,0.36,color=COL[d.split()[0]],label=('6-h notice, pre-charge' if j==0 else None)); ax.bar(j+0.18,st,0.36,color=COL[d.split()[0]],alpha=0.45,hatch='//',label=('static floor (no notice needed)' if j==0 else None))
    ax.text(j+0.18,st+4,f'+{(st-pc)/pc*100:.0f}%',ha='center',fontsize=10.1)
ax.set_xticks(range(len(des))); ax.set_xticklabels(['Li-only\n7 h f0.5','Li-only\n7 h f0.6','Li-only\n8 h f0.5','Li+Li\n2+6 h','Li+VRFB\n2+6 h\n0.5P','Li+VRFB\n2+6 h\n0.7P'],fontsize=9.5); ax.set_ylim(760,1000); ax.set_ylabel('20-yr NPC (M$, held-out mean)'); from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor='#9a9a9a',label='6 h notice, pre-charge (solid)'),Patch(facecolor='#9a9a9a',alpha=0.45,hatch='//',label='static floor, no notice (hatched)'),Patch(color=COL['Li-only'],label='Li-ion only'),Patch(color=COL['Li+Li'],label='Li-ion / Li-ion partition'),Patch(color=COL['Li+VRFB'],label='Li-ion / VRFB hybrid')],frameon=False,fontsize=9.5,loc='upper left',ncol=1)
lab(ax,'b')
plt.savefig('figures_v4/Fig3_heldout_stress.png',dpi=250,facecolor='white'); plt.savefig('submission/Figure3.png',dpi=300,facecolor='white'); plt.savefig('submission/hires/Figure3.pdf',facecolor='white'); plt.savefig('submission/hires/Figure3_600dpi.png',dpi=600,facecolor='white'); plt.close()
# ---------------- Fig 4: thermal set-point & climate ----------------
A3=json.load(open('g3_analysis.json')); TSET=[20,25,30,35]
fig,axs=plt.subplots(1,3,figsize=(13,4.8)); fig.subplots_adjust(wspace=0.40,left=0.06,right=0.99,bottom=0.26,top=0.9)
ax=axs[0]; cn='Sterling VA (measured TMY)'
for d,ls in [('Li-only Li7h f0.6','-'),('Li+Li 2+6@0.7 f0.5/0.5','-'),('Li+VRFB 2+6@0.7 f0.5/0.8','-')]:
    by_=A3['tset'][cn][d]['by']; ax.plot(TSET,[by_[str(float(t))]['npv'] for t in TSET],marker='o',color=COL[d.split()[0]],label=d)
ax.set_xlabel('Li container thermostat set-point (°C)'); ax.set_ylabel('20-yr NPC (M$)'); lab(ax,'a')
ax2=ax.twinx(); by_=A3['tset'][cn]['Li-only Li7h f0.6']['by']; ax2.plot(TSET,[by_[str(float(t))]['life'] for t in TSET],ls=':',color=GRAY,label='Li-ion life, Li-only 7 h f0.6 (right axis)'); ax2.set_ylabel('Li-ion life, Li-only 7 h f0.6 (yr)',color=GRAY); ax2.spines['right'].set_visible(True); h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2,frameon=False,fontsize=9.7,loc='upper center',bbox_to_anchor=(0.5,-0.2),ncol=2)
ax=axs[1]; cl=list(A3['rank'].keys()); x=np.arange(len(cl))
ax.bar(x-0.27,[A3['rank'][c]['li_best'] for c in cl],0.27,color=NAVY,label='Li-only (best)'); ax.bar(x,[A3['rank'][c]['row']['Li+Li 2+6@0.7 f0.5/0.5'] for c in cl],0.27,color=AMBER,label='Li+Li'); ax.bar(x+0.27,[A3['rank'][c]['hy_best'] for c in cl],0.27,color=TEAL,label='Li+VRFB (best)')
for i,c in enumerate(cl): ax.text(i+0.27,A3['rank'][c]['hy_best']+5,f"+{A3['rank'][c]['premium_pct']:.1f}%",ha='center',fontsize=9.5)
ax.set_xticks(x); ax.set_xticklabels([c.split(' (')[0] for c in cl],fontsize=10.1,rotation=20); ax.set_ylim(760,960); ax.set_ylabel('NPC at each design\'s optimal set-point (M$)'); ax.legend(frameon=False,fontsize=10.1,loc='upper left')
lab(ax,'b')
wcsv('Fig4b_climate',['climate','Li_only_best','LiLi','hybrid_best','premium_pct'],[[c,f"{A3['rank'][c]['li_best']:.1f}",f"{A3['rank'][c]['row']['Li+Li 2+6@0.7 f0.5/0.5']:.1f}",f"{A3['rank'][c]['hy_best']:.1f}",f"{A3['rank'][c]['premium_pct']:.2f}"] for c in cl])
ax=axs[2]; qs=['1.0','1.5','2.0','2.5','3.0','4.0','5.0','10.0','20.0','50.0','None']; xl=['1','1.5','2','2.5','3','4','5','10','20','50','∞']; xv=[1,1.5,2,2.5,3,4,5,10,20,50,120]
for d,c_ in [('Li-only Li7h f0.6',NAVY),('Li+VRFB 2+6@0.7 f0.5/0.8',TEAL)]:
    for cn_,ls in [('Sterling VA (measured TMY)','-'),('NEOM (synthetic TMY)','--')]:
        v=A3['qmax'][cn_][d]; ax.plot(xv,[v[q]['npv'] for q in qs],marker='o',ms=4,ls=ls,color=c_,label=f"{d.split()[0]} · {cn_.split(' (')[0]}")
ax.set_xscale('log'); ax.set_xticks([1,1.5,2,3,5,10,20,50,120]); ax.set_xticklabels(['1','1.5','2','3','5','10','20','50','∞']); ax.minorticks_off(); ax.set_xlabel('Cooling capacity (kW$_\mathrm{th}$ MWh$^{-1}$; ∞ = unlimited)'); ax.set_ylabel('NPC (M$), set-point 25 °C'); ax.legend(frameon=False,fontsize=9.5)
lab(ax,'c')
wcsv('Fig4c_cooling',['climate','design','q_kWth_per_MWh','NPC_M','Tcell_max','Li_life','kWth'],[[cn_,d,q,f"{A3['qmax'][cn_][d][q]['npv']:.1f}",f"{A3['qmax'][cn_][d][q]['Tmax']:.1f}",f"{A3['qmax'][cn_][d][q]['life']:.2f}",f"{A3['qmax'][cn_][d][q]['kwth']:.0f}"] for cn_ in A3['qmax'] for d in A3['qmax'][cn_] for q in qs])
plt.savefig('figures_v4/Fig4_thermal.png',dpi=250,facecolor='white'); plt.savefig('submission/Figure4.png',dpi=300,facecolor='white'); plt.savefig('submission/hires/Figure4.pdf',facecolor='white'); plt.savefig('submission/hires/Figure4_600dpi.png',dpi=600,facecolor='white'); plt.close()
# ---------------- Fig 5: levers & screening ----------------
S=json.load(open('g5_chiT_summary.json')); rows=json.load(open('g5_chiT_rows.json')); be=json.load(open('g3_licost_be.json'))
fig,axs=plt.subplots(1,3,figsize=(13,4.6)); fig.subplots_adjust(wspace=0.38,left=0.06,right=0.98,bottom=0.24,top=0.9)
ax=axs[0]; cn='Sterling VA (measured TMY)'; mp=dict(A3['map'][cn]); keep=[i for i,m in enumerate(mp['RF']) if m!=0.75]; mp['RF']=[mp['RF'][i] for i in keep]; Z=np.array(mp['dNPV'])[:,keep]
im=ax.imshow(Z,cmap='RdBu',vmin=-150,vmax=150,aspect='auto',origin='lower',extent=[mp['RF'][0]-0.05,mp['RF'][-1]+0.05,-0.5,len(mp['AG'])-0.5])
ax.set_yticks(range(len(mp['AG']))); ax.set_yticklabels([f'×{a}' for a in mp['AG']]); ax.set_ylabel('Li aging-rate multiplier')
for i,a in enumerate(mp['AG']):
    for j,m in enumerate(mp['RF']): ax.text(m,i,f'{Z[i,j]:+.0f}',ha='center',va='center',fontsize=9.5,color=('white' if abs(Z[i,j])>90 else 'black'))
for xx,lb in [(0.93,'electrode\n1.5× j'),(0.744,'plant-type\n+ electrode'),(0.6,'long-term\ntarget'),(A3['breakeven'][cn]['rf_mult_be'],'break-even\n(×1 aging)')]:
    ax.axvline(xx,color='k',ls=':',lw=0.8); ax.text(xx,-0.95,lb,fontsize=8.5,ha='center',va='top',clip_on=False)
ax.set_xlabel('VRFB capex multiplier',labelpad=30); lab(ax,'a')
wcsv('Fig5a_lever_map',['aging_mult']+[f'rf_{m}' for m in mp['RF']],[[a]+[f'{z:.1f}' for z in row] for a,row in zip(mp['AG'],Z)])
ax=axs[1]
x=np.array([r['chi_proxy'] for r in rows]); y=np.array([r['dNPV'] for r in rows]); ho=np.array([r['seed']==2 for r in rows])
ax.scatter(x[~ho],y[~ho],s=16,c='#bdbdbd',alpha=0.7,edgecolor='none',label='training cells (realizations 0–1), threshold calibrated here'); ax.scatter(x[ho],y[ho],s=5,c=RED2,marker='x',linewidths=0.5,alpha=0.9,label='held-out cells (realization 2), not used for calibration')
ax.axhline(0,color='k',lw=0.6,label='ΔNPC = 0 (cost parity)'); ax.axvline(S['chi_proxy']['threshold'],color=NAVY,ls='--',lw=1.2,label=f"calibrated threshold $\\chi_T^{{\\,\\mathrm{{proxy}}}}$ = {S['chi_proxy']['threshold']:.2f}"); ax.axvline(1,color=GRAY,ls=':',lw=1.0,label=r'$\chi_T^{\,\mathrm{proxy}}$ = 1 (naive threshold)')
ax.set_xlabel(r'Prospective cost proxy $\chi_T^{\,\mathrm{proxy}}$ (–)'); ax.set_ylabel('ΔNPC hybrid − Li-only (M$)'); ax.set_xlim(0,3); ax.set_ylim(-560,230); ax.legend(frameon=False,fontsize=8.9,loc='lower left')
lab(ax,'b')
ax=axs[2]
labels=[r'$\chi_T^{\,\mathrm{sim}}$'+'\n(accounting)',r'$\chi_T^{\,\mathrm{proxy}}$'+'\n(prospective)'];
for i,k in enumerate(['chi_sim','chi_proxy']):
    h=S[k]['heldout']; ch=S[k]['climate_holdout']['heldout']
    def wil(p,n,z=1.96):
        c=(p+z*z/(2*n))/(1+z*z/n); hw=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n); return c-hw,c+hw
    lo1,hi1=wil(h['acc'],h['n']); lo2,hi2=wil(ch['acc'],ch['n'])
    ax.bar(i-0.2,h['acc']*100,0.4,color=TEAL,yerr=[[ (h['acc']-lo1)*100],[(hi1-h['acc'])*100]],capsize=3,label=('held-out realization (n = 3,840 cells)' if i==0 else None)); ax.bar(i+0.2,ch['acc']*100,0.4,color=AMBER,yerr=[[(ch['acc']-lo2)*100],[(hi2-ch['acc'])*100]],capsize=3,label=('held-out climates (n = 7,680 cells)' if i==0 else None))
    ax.text(i-0.2,hi1*100+0.3,f"{h['acc']*100:.1f} %\nFP {h['FP']}",ha='center',fontsize=9.5); ax.text(i+0.2,hi2*100+0.3,f"{ch['acc']*100:.1f} %\nFP {ch['FP']}",ha='center',fontsize=9.5)
ax.set_xticks([0,1]); ax.set_xticklabels(labels); ax.set_ylim(90,101); ax.set_ylabel('Classification accuracy (%)'); ax.legend(frameon=False,fontsize=9.5,loc='upper right')
lab(ax,'c')
plt.savefig('figures_v4/Fig5_levers_screening.png',dpi=250,facecolor='white'); plt.savefig('submission/Figure5.png',dpi=300,facecolor='white'); plt.savefig('submission/hires/Figure5.pdf',facecolor='white'); plt.savefig('submission/hires/Figure5_600dpi.png',dpi=600,facecolor='white'); plt.close()
print('figures done')
