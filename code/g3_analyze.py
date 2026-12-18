"""Post-process G3: optimal set-point per design/climate, ranking at optimal set-points, breakeven VRFB cost multiplier and Li ageing multiplier."""
import numpy as np, json, pickle, sys, os, collections
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sim6 import *
from g3_thermal import CLIM, DES, TSET
P=100; agg=AGG['64']
C=pickle.load(open('g3_cache.pkl','rb'))
TA={c:np.load('weather/'+f)[1] for c,f in CLIM.items()}
def npv_of(r,rf_mult=1.0,age_mult=1.0,q_max=None,cache={}):
    key=(r['design'],r['clim'],r['Tset'],r['seed'])
    th=cache.setdefault(key,{})
    e=econ(P,DES[r['design']],r['res'],PARAMS,agg,TA[r['clim']],T_set=r['Tset'],rf_mult=rf_mult,age_mult=age_mult,q_max=q_max,th_cache=th)
    return e['npv_M'],e
G=collections.defaultdict(list)
for r in C: G[(r['design'],r['clim'],r['Tset'])].append(r)
def mean_npv(dn,cn,ts,**kw): return float(np.mean([npv_of(r,**kw)[0] for r in G[(dn,cn,ts)]]))
OUT={'tset':{},'rank':{},'breakeven':{},'map':{}}
print('=== NPV (M$, mean of 3 seeds) by set-point; * = optimum ===')
for cn in CLIM:
    OUT['tset'][cn]={}
    print('\n--',cn)
    for dn in DES:
        vals={ts:mean_npv(dn,cn,ts) for ts in TSET}; best=min(vals,key=vals.get)
        info={ts:dict(npv=vals[ts],life=float(np.mean([r['li_life'] for r in G[(dn,cn,ts)]])),m_cal=float(np.mean([r['m_cal'] for r in G[(dn,cn,ts)]])),hvac=float(np.mean([r['hvac_MWh'] for r in G[(dn,cn,ts)]])),
                      Tcell=float(np.mean([r['Tcell'] for r in G[(dn,cn,ts)]])),hvac_kwth=float(np.mean([r['hvac_kwth'] for r in G[(dn,cn,ts)]])),EENS=float(np.mean([r['EENS'] for r in G[(dn,cn,ts)]]))) for ts in TSET}
        OUT['tset'][cn][dn]=dict(best=best,by=info)
        print(f"{dn:26s} "+'  '.join(f"{ts:.0f}C:{vals[ts]:7.1f}{'*' if ts==best else ' '} (life {info[ts]['life']:.1f}, HVAC {info[ts]['hvac']:.0f})" for ts in TSET))
print('\n=== ranking at each design\'s own optimal set-point ===')
for cn in CLIM:
    row={dn:OUT['tset'][cn][dn]['by'][OUT['tset'][cn][dn]['best']]['npv'] for dn in DES}
    li=min(row['Li-only Li7h f0.5'],row['Li-only Li7h f0.6']); hy=min(row['Li+VRFB 2+6@0.5 f0.5/0.8'],row['Li+VRFB 2+6@0.7 f0.5/0.8'])
    OUT['rank'][cn]=dict(row=row,li_best=li,hy_best=hy,premium_pct=(hy-li)/li*100)
    print(f"{cn:28s} Li-only best {li:7.1f}  Li+Li {row['Li+Li 2+6@0.7 f0.5/0.5']:7.1f}  hybrid best {hy:7.1f}  hybrid premium {(hy-li)/li*100:+.1f}%")
print('\n=== breakeven levers (Li7h f0.6 vs H2+6@0.7 f0.5/0.8, both EOL-robust firm designs; each at its optimal set-point) ===')
def be(cn,li='Li-only Li7h f0.6',hy='Li+VRFB 2+6@0.7 f0.5/0.8'):
    tl=OUT['tset'][cn][li]['best']; th=OUT['tset'][cn][hy]['best']
    nl=mean_npv(li,cn,tl)
    # VRFB cost multiplier breakeven
    lo,hi=0.2,1.5
    for _ in range(30):
        m=(lo+hi)/2; nh=mean_npv(hy,cn,th,rf_mult=m)
        if nh>nl: hi=m
        else: lo=m
    m_rf=(lo+hi)/2
    # ageing multiplier breakeven (both designs age faster; hybrid has less Li)
    lo,hi=0.5,8.0; found=None
    for _ in range(30):
        a=(lo+hi)/2; d=mean_npv(hy,cn,th,age_mult=a)-mean_npv(li,cn,tl,age_mult=a)
        if d>0: lo=a
        else: hi=a
    m_age=(lo+hi)/2 if hi<7.9 else None
    return dict(T_li=tl,T_hy=th,npv_li=nl,npv_hy=mean_npv(hy,cn,th),rf_mult_be=m_rf,age_mult_be=m_age)
for cn in CLIM:
    b=be(cn); OUT['breakeven'][cn]=b
    print(f"{cn:28s} Tset Li {b['T_li']:.0f}/hy {b['T_hy']:.0f}  NPV {b['npv_li']:.1f} vs {b['npv_hy']:.1f}  breakeven VRFB cost x{b['rf_mult_be']:.2f}  breakeven Li ageing x{(b['age_mult_be'] if b['age_mult_be'] else float('nan')):.2f}")
print('\n=== 2-D map: winner (H=hybrid, L=Li-only) over VRFB cost multiplier x Li ageing multiplier, at optimal set-points ===')
RF=[0.5,0.6,0.7,0.75,0.8,0.9,1.0]; AG=[1.0,1.5,2.0,3.0,4.0]
for cn in CLIM:
    tl=OUT['tset'][cn]['Li-only Li7h f0.6']['best']; th=OUT['tset'][cn]['Li+VRFB 2+6@0.7 f0.5/0.8']['best']; M=[]
    for a in AG:
        row=[]
        for m in RF:
            d=mean_npv('Li+VRFB 2+6@0.7 f0.5/0.8',cn,th,rf_mult=m,age_mult=a)-mean_npv('Li-only Li7h f0.6',cn,tl,age_mult=a); row.append(d)
        M.append(row)
    OUT['map'][cn]=dict(RF=RF,AG=AG,dNPV=M)
    print(cn); [print('  age x%.1f: '%a+' '.join(f"{'H' if d<0 else 'L'}{d:+6.0f}" for d in row)) for a,row in zip(AG,M)]
# HVAC capacity sensitivity (finite cooling 2 / 4 kW_th per MWh) at Sterling & NEOM, 25 C
print('\n=== finite cooling capacity sensitivity (NPV, mean 3 seeds) ===')
OUT['qmax']={}
for cn in ['Sterling VA (measured TMY)','NEOM (synthetic TMY)']:
    OUT['qmax'][cn]={}
    for dn in ['Li-only Li7h f0.6','Li+VRFB 2+6@0.7 f0.5/0.8']:
        vals={}
        for q in [1.0,1.5,2.0,2.5,3.0,4.0,5.0,10.0,20.0,50.0,None]:
            es=[npv_of(r,q_max=q)[1] for r in G[(dn,cn,25.0)]]
            vals[str(q)]=dict(npv=float(np.mean([e['npv_M'] for e in es])),Tmax=float(np.mean([e['Tcell_max'] for e in es])),life=float(np.mean([e['li_life'] for e in es])),kwth=float(np.mean([e['hvac_kwth'] for e in es])))
        OUT['qmax'][cn][dn]=vals; print(cn,dn,{k:(round(v['npv'],1),round(v['Tmax'],1),round(v['life'],2),round(v['kwth'])) for k,v in vals.items()})
json.dump(OUT,open('g3_analysis.json','w'),indent=1,default=float)
