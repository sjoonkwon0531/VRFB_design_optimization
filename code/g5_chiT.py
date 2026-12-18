"""G5: economic accounting ratio chi_T^sim vs prospective analytic proxy chi_T^proxy; training (seeds 0-1) / held-out (seed 2) classification.
Scenario grid: 6 climates x 4 set-points x VRFB cost mult {0.4..1.0} x Li cost mult {1.0,1.5,2.0} x Li ageing mult {1,1.5,2,3}.
Designs: Li-only Li8h f0.7 vs Li+VRFB 3+6@0.7 f0.5/0.8 (both EOL-robust firm designs)."""
import numpy as np, json, pickle, sys, os, collections, itertools
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sim6 import *
from g3_thermal import CLIM, DES, TSET
P=100; agg=AGG['64']; C=pickle.load(open('g3_cache.pkl','rb')); TA={c:np.load('weather/'+f)[1] for c,f in CLIM.items()}
LI='Li-only Li7h f0.6'; HY='Li+VRFB 2+6@0.7 f0.5/0.8'
G=collections.defaultdict(dict)
for r in C: G[(r['design'],r['clim'],r['Tset'])][r['seed']]=r
TH={}
def ec(r,rf,lim,ag):
    p=dict(PARAMS); p['li_e_usd_kwh']*=lim; p['li_p_usd_kw']*=lim
    th=TH.setdefault((r['design'],r['clim'],r['Tset'],r['seed']),{})
    return econ(P,DES[r['design']],r['res'],p,agg,TA[r['clim']],T_set=r['Tset'],rf_mult=rf,age_mult=ag,th_cache=th)
RF=[0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2]; LM=[0.75,1.0,1.25,1.5]; AG=[0.75,1.0,1.5,2.0]
rows=[]
r_=PARAMS['disc']; T_=20; A=sum(1/(1+r_)**y for y in range(1,T_+1)); d=lambda v,y:v/(1+r_)**y
for cn in CLIM:
    for ts in TSET:
        for seed in range(3):
            rl=G[(LI,cn,ts)][seed]; rh=G[(HY,cn,ts)][seed]
            for rf,lim,ag in itertools.product(RF,LM,AG):
                el=ec(rl,rf,lim,ag); eh=ec(rh,rf,lim,ag); pl=el['parts_M']; ph=eh['parts_M']
                # simulation accounting ratio: avoided Li-side cost / VRFB-layer net ownership cost
                num=(pl['li_capex']+pl['li_repl']+pl['hvac_capex']+pl['opex'])-(ph['li_capex']+ph['li_repl']+ph['hvac_capex']+ph['opex']-(ph['l2_capex']*0))  # opex includes rf opex in hybrid -> remove below
                rf_opex=(6*P*1e3*PARAMS['rf_opex_usd_kwh_yr'])*A/1e6
                num=(pl['li_capex']+pl['li_repl']+pl['hvac_capex']+(pl['opex']))-(ph['li_capex']+ph['li_repl']+ph['hvac_capex']+(ph['opex']-rf_opex))
                den=ph['l2_capex']+ph['rf_stack_repl']+ph['resid']+rf_opex
                chi_sim=num/den
                # prospective proxy from inputs only (no dispatch): avoided Li energy 500 MWh (8h-3h) at Li cost, replacements from proxy life at set-point
                # proxy life: calendar-only at set-point & 50 % SOC + assumed 150 EFC/yr at DOD 0.5
                Tk=ts+273.15; mcal=np.exp(AGING['b2']*(1/Tk-1/AGING['T_ref'])); fade=0.2*150*(0.5/0.8)**0.5/(PARAMS['li_cycle_life']/ag)*1.0+PARAMS['li_cal_fade']*ag*mcal
                life=0.2/fade; nrep=[t for t in np.arange(life,T_,life)]
                cL=PARAMS['li_e_usd_kwh']*lim*1e3; dE=(8-3)*P
                avoided=dE*cL*(1+sum((1-PARAMS['li_cost_decline'])**t/(1+r_)**t for t in nrep))*(1+PARAMS['li_opex_frac']*A)/1e6
                rfcap=(0.7*P*1e3*PARAMS['rf_stack_usd_kw']+6*P*1e3*(PARAMS['rf_elec_usd_kwh']+PARAMS['rf_tank_usd_kwh']))*rf
                rfown=(rfcap+rf_opex*1e6+d(0.8*0.7*P*1e3*PARAMS['rf_stack_usd_kw']*rf,PARAMS['rf_stack_life'])-d(0.6*6*P*1e3*PARAMS['rf_elec_usd_kwh']*rf,T_))/1e6
                chi_proxy=avoided/rfown
                rows.append(dict(clim=cn,Tset=ts,seed=seed,rf=rf,lim=lim,ag=ag,dNPV=eh['npv_M']-el['npv_M'],chi_sim=chi_sim,chi_proxy=chi_proxy,life_li=el['li_life'],life_proxy=life))
json.dump(rows,open('g5_chiT_rows.json','w'),default=float)
tr=[x for x in rows if x['seed']<2]; ho=[x for x in rows if x['seed']==2]
def calib(rows,key):
    # choose threshold maximizing accuracy on training rows
    xs=np.array([x[key] for x in rows]); y=np.array([x['dNPV']<0 for x in rows])
    cands=np.unique(np.round(xs,3)); best=(0,None)
    for t in cands:
        acc=np.mean((xs>=t)==y)
        if acc>best[0]: best=(acc,t)
    return best
def confusion(rows,key,t):
    xs=np.array([x[key] for x in rows]); y=np.array([x['dNPV']<0 for x in rows]); pred=xs>=t
    return dict(n=len(rows),acc=float(np.mean(pred==y)),TP=int((pred&y).sum()),FP=int((pred&~y).sum()),FN=int((~pred&y).sum()),TN=int((~pred&~y).sum()),hybrid_wins=int(y.sum()))
OUT={}
for key in ['chi_sim','chi_proxy']:
    acc,t=calib(tr,key); OUT[key]=dict(threshold=float(t),train=confusion(tr,key,t),heldout=confusion(ho,key,t),at1=confusion(ho,key,1.0))
    print(key,'threshold*',t,'train',OUT[key]['train'],'\n   held-out',OUT[key]['heldout'],'\n   held-out @1.0',OUT[key]['at1'])
# held-out climate test: calibrate on measured-TMY climates (Sterling, Tokyo) all seeds, test on synthetic-climate rows
mc=[x for x in rows if 'measured' in x['clim']]; sc=[x for x in rows if 'measured' not in x['clim']]
for key in ['chi_sim','chi_proxy']:
    acc,t=calib(mc,key); OUT[key]['climate_holdout']=dict(threshold=float(t),train=confusion(mc,key,t),heldout=confusion(sc,key,t)); print(key,'climate hold-out',OUT[key]['climate_holdout'])
print('grid size',len(rows),'hybrid wins fraction',np.mean([x['dNPV']<0 for x in rows]))
json.dump(OUT,open('g5_chiT_summary.json','w'),indent=1)
