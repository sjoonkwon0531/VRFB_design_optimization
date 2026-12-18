"""SI figures/tables v4: S1 ratio validation, S2 LP gap, S3 LCOS breakdown, S4 cost/carbon parts, S5 thermal traces."""
import numpy as np, json, collections, csv, sys, os
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
NAVY,TEAL,AMBER,GREEN,RED,GRAY='#12324A','#1C7293','#D98324','#3E7C59','#B5443B','#7A7A7A'
def wcsv(name,header,rows):
    with open(f'figdata/{name}.csv','w',newline='') as f: w=csv.writer(f); w.writerow(header); w.writerows(rows)
# ---- S1: event-level ratios ----
Q=json.load(open('g5_ratios.json'))
fig,axs=plt.subplots(1,3,figsize=(12,3.8)); fig.subplots_adjust(wspace=0.32,left=0.06,right=0.98,bottom=0.16,top=0.88)
ax=axs[0]
for d,c,m in [('Li-only Li7h f0.4',NAVY,'o'),('Li-only Li7h f0.5',NAVY,'s'),('Li+VRFB 2+6@0.5 f0.5/0.5',TEAL,'^'),('Li+VRFB 2+6@0.7 f0.5/0.8',TEAL,'v'),('Li+Li 2+6@0.7 f0.5/0.5',AMBER,'D')]:
    q=[x for x in Q if x['design']==d]; ax.scatter([x['chiE'] for x in q],[max(x['ENS'],0.01) for x in q],s=14,c=c,marker=m,alpha=0.7,label=d,edgecolor='none')
ax.set_yscale('log'); ax.set_xscale('log'); ax.axvline(1,color=GRAY,ls='--'); ax.set_xlabel('χ_E (deliverable energy at onset / event deficit, corrected; log)'); ax.set_ylabel('Event unserved energy (MWh, floor 0.01)'); ax.legend(frameon=False,fontsize=6.5)
ax.set_title('a  χ_E vs outcome, 10 realizations × 7 designs',loc='left',fontsize=9.5,fontweight='bold')
ax=axs[1]
day=[x for x in Q if x['pv_mean']>5 and x['Edef_old']>0]
ax.scatter([x['Edef_old'] for x in day],[x['Edef'] for x in day],s=10,c=NAVY,alpha=0.6); lim=max(x['Edef_old'] for x in day); ax.plot([0,lim],[0,lim],color=GRAY,lw=0.8)
ax.set_xlabel('Deficit, v3 form (1−cap)(L−PV)⁺ (MWh)'); ax.set_ylabel('Deficit, corrected [(1−cap)L+aux−PV]⁺ (MWh)'); ax.set_title('b  Daytime events: corrected deficit is smaller',loc='left',fontsize=9.5,fontweight='bold')
ax=axs[2]
fin=[x for x in Q if np.isfinite(x['chiR'])]
ax.scatter([min(x['chiR'],10) for x in fin],[max(x['ENS'],0.01) for x in fin],s=12,c=TEAL,alpha=0.6); ax.set_yscale('log'); ax.axvline(1,color=GRAY,ls='--')
ax.set_xlabel('χ_R (refill capacity in lead / reserve shortfall at lead start, cap 10)'); ax.set_ylabel('Event unserved energy (MWh)'); ax.set_title('c  χ_R (shortfall form)',loc='left',fontsize=9.5,fontweight='bold')
plt.savefig('figures_v4/FigS1_ratios.png',dpi=220,facecolor='white'); plt.close()
wcsv('FigS1_ratios',['seed','design','start_day','dur_h','pv_mean','Edef_corr','Edef_v3','deliverable','chiE','chiE_v3','chiP','shortfall','refill','chiR','ENS','uns_max_MW','soc1','soc2'],
     [[x['seed'],x['design'],f"{x['start_day']:.2f}",f"{x['dur_h']:.2f}",f"{x['pv_mean']:.1f}",f"{x['Edef']:.1f}",f"{x['Edef_old']:.1f}",f"{x['deliv']:.1f}",f"{x['chiE']:.3f}",f"{x['chiE_old']:.3f}",f"{x['chiP']:.2f}",f"{x['short_MWh']:.1f}",f"{x['refill_MWh']:.1f}",('inf' if not np.isfinite(x['chiR']) else f"{x['chiR']:.2f}"),f"{x['ENS']:.3f}",f"{x['uns_max']:.2f}",f"{x['soc1']:.3f}",('' if x['soc2'] is None else f"{x['soc2']:.3f}")] for x in Q])
stats=dict(n=len(Q),fail=sum(x['ENS']>1e-6 for x in Q),fail_chiE_lt1=sum(x['ENS']>1e-6 and x['chiE']<1 for x in Q),ok_chiE_lt1=sum(x['ENS']<=1e-6 and x['chiE']<1 for x in Q),
           min_chiE_ok=min(x['chiE'] for x in Q if x['ENS']<=1e-6),max_chiE_fail=max([x['chiE'] for x in Q if x['ENS']>1e-6],default=None),chiP_min=min(x['chiP'] for x in Q),
           day_ratio_mean=float(np.mean([x['Edef']/x['Edef_old'] for x in day])),day_ratio_min=float(min(x['Edef']/x['Edef_old'] for x in day)),n_day=len(day),
           chiR_lt1=sum(np.isfinite(x['chiR']) and x['chiR']<1 for x in Q),chiR_lt1_fail=sum(np.isfinite(x['chiR']) and x['chiR']<1 and x['ENS']>1e-6 for x in Q))
json.dump(stats,open('g5_ratio_stats.json','w'),indent=1,default=float); print(stats)
# ---- S2: LP ----
L=json.load(open('lp_bench.json')); wcsv('TableS_LP',['seed','design','LP_op_cost_M','rule_op_cost_M','gap_pct','LP_EENS','rule_EENS'],[[r['seed'],r['design'],f"{r['tot_lp_M']:.2f}",f"{r['tot_rb_M']:.2f}",f"{r['gap_pct']:.2f}",f"{r['lp']['EENS']:.2f}",f"{r['rule']['EENS']:.2f}"] for r in L])
# ---- S3: LCOS breakdown & cost parts ----
R=json.load(open('g1_results.json'))
def rows(name): return [r for r in R if r['design']==name and r['policy']=='precharge' and r['alloc']=='split']
out=[]
for name in ['H2+6@0.5 f0.5/0.8','H2+6@0.7 f0.5/0.8','H2+6@0.7 f0.5/0.5','H2+6@0.7 f0.5/0.8 static']:
    rr=[r for r in R if r['design']==name and r['alloc']=='split' and (r['policy']=='static' if 'static' in name else r['policy']=='precharge')]
    if not rr: continue
    l=[r['lcos'] for r in rr]; p={k:np.mean([x['parts_M'][k] for x in l]) for k in l[0]['parts_M']}
    out.append([name,f"{np.mean([r['l2_EFC'] for r in rr]):.0f}",f"{np.mean([x['C_rf_MWh_yr'] for x in l]):.0f}",f"{np.mean([x['D_rf_MWh_yr'] for x in l]):.0f}",f"{np.mean([r['pump_GWh'] for r in rr])*1e3:.0f}",f"{np.mean([r['chill_MWh'] for r in rr]):.0f}",
                f"{p['capex']:.1f}",f"{p['opex']:.1f}",f"{p['pump']:.1f}",f"{p['chiller']:.1f}",f"{p['stack_repl']:.1f}",f"{p['residual']:.1f}",f"{np.mean([x['D_disc'] for x in l])/1e3:.0f}",f"{np.mean([x['lcos_nc'] for x in l]):.0f}",f"{np.mean([x['lcos_ci_hi'] for x in l]):.0f}"])
wcsv('TableS_LCOS',['design','EFC_yr','C_rf_MWh_yr','D_rf_MWh_yr','pump_MWh_yr','chiller_MWh_yr','capex_M','opex_NPV_M','pump_NPV_M','chiller_NPV_M','stack_repl_NPV_M','residual_NPV_M','D_disc_GWh','LCOS_nc_$/MWh','LCOS_ci_hi_$/MWh'],out)
parts=[]
for name in ['Li7h f0.5','Li7h f0.6','Li8h f0.5','LiLi2+6@0.7 f0.5/0.5','H2+6@0.5 f0.5/0.8','H2+6@0.7 f0.5/0.8']:
    rr=rows(name); p={k:np.mean([r['parts'][k] for r in rr]) for k in rr[0]['parts']}
    parts.append([name]+[f"{p[k]:.1f}" for k in ['li_capex','l2_capex','hvac_capex','pv_capex','grid','opex','li_repl','l2_repl','rf_stack_repl','resid','uns']]+[f"{np.mean([r['npv'] for r in rr]):.1f}",f"{np.mean([r['grid_GWh'] for r in rr]):.1f}",f"{np.mean([r['aux_GWh'] for r in rr]):.2f}",f"{np.mean([r['hvac_MWh'] for r in rr]):.0f}",f"{np.mean([r['pump_GWh'] for r in rr])*1e3:.0f}",f"{np.mean([r['co2'] for r in rr]):.0f}",f"{np.mean([r['co2_op'] for r in rr]):.0f}",f"{np.mean([r['li_life'] for r in rr]):.2f}",f"{np.mean([r['li_EFC'] for r in rr]):.0f}",f"{np.mean([r['soc1_mean'] for r in rr]):.2f}",f"{np.mean([r['m_cal'] for r in rr]):.2f}",f"{np.mean([r['precharge_MWh'] for r in rr])/1e3:.1f}"])
wcsv('TableS_costparts',['design','Li_capex','L2_capex','HVAC_capex','PV_capex','grid_energy_carbon_NPV','opex_NPV','Li_repl_NPV','L2_repl_NPV','RF_stack_repl','RF_residual','unserved','NPC_M','grid_GWh_yr','aux_GWh_yr','HVAC_MWh_yr','pump_MWh_yr','CO2_20yr_kt','CO2_op_kt','Li_life_yr','Li_EFC_yr','Li_SOC_mean','m_cal','precharge_GWh_yr'],parts)
print('SI tables done')
