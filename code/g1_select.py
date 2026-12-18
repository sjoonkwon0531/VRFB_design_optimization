"""G1 selection: per architecture, least-cost design feasible on ALL training seeds under EENS <= eps (eps=1 firm, 10 moderate, 60 loose)."""
import json, numpy as np, collections, csv
R=json.load(open('g1_results.json'))
by=collections.defaultdict(list)
for r in R: by[(r['arch'],r['design'],r['policy'],r['alloc'])].append(r)
rows=[]
for k,v in by.items():
    if len(v)<5: continue
    E=[x['EENS'] for x in v]; npv=[x['npv'] for x in v]
    rows.append(dict(arch=k[0],design=k[1],policy=k[2],alloc=k[3],n=len(v),EENS_mean=np.mean(E),EENS_max=max(E),EENS_all=E,npv_mean=np.mean(npv),npv_sd=np.std(npv),
                     li_life=np.mean([x['li_life'] for x in v]),l2_life=(np.mean([x['l2_life'] for x in v]) if v[0]['l2_life'] else None),
                     hvac=np.mean([x['hvac_MWh'] for x in v]),aux=np.mean([x['aux_GWh'] for x in v]),co2=np.mean([x['co2'] for x in v]),
                     soc1=np.mean([x['soc1_mean'] for x in v]),soc2=np.mean([x['soc2_mean'] for x in v]),capex=np.mean([x['capex'] for x in v]),
                     worst_event=max(max(e['ENS_MWh'] for e in x['events']) for x in v),m_cal=np.mean([x['m_cal'] for x in v])))
rows.sort(key=lambda r:(r['arch'],r['npv_mean']))
with open('g1_table.csv','w',newline='') as f:
    w=csv.writer(f); w.writerow(['arch','design','policy','alloc','EENS_mean','EENS_max','worst_event_MWh','NPV_mean_M','NPV_sd','Li_life','L2_life','HVAC_MWh','aux_GWh','CO2_kt','SOC1','SOC2','m_cal'])
    for r in rows: w.writerow([r['arch'],r['design'],r['policy'],r['alloc'],f"{r['EENS_mean']:.3f}",f"{r['EENS_max']:.3f}",f"{r['worst_event']:.3f}",f"{r['npv_mean']:.1f}",f"{r['npv_sd']:.1f}",f"{r['li_life']:.2f}",(f"{r['l2_life']:.2f}" if r['l2_life'] else ''),f"{r['hvac']:.0f}",f"{r['aux']:.2f}",f"{r['co2']:.0f}",f"{r['soc1']:.2f}",f"{r['soc2']:.2f}",f"{r['m_cal']:.2f}"])
SEL={}
for eps in [1.0,10.0,60.0]:
    print(f'\n=== least-cost feasible design per architecture, EENS <= {eps} MWh/yr on all 5 seeds ===')
    SEL[eps]={}
    for arch in ['Li-only','Li+Li','Li+VRFB']:
        cand=[r for r in rows if r['arch']==arch and r['EENS_max']<=eps]
        if not cand: print(arch,'none feasible'); continue
        b=min(cand,key=lambda r:r['npv_mean'])
        SEL[eps][arch]=b
        print(f"{arch:8s} {b['design']:28s} {b['policy']:9s} {b['alloc']:12s} NPV {b['npv_mean']:7.1f}±{b['npv_sd']:.1f}  EENS mean {b['EENS_mean']:.3f} max {b['EENS_max']:.3f} worst-event {b['worst_event']:.3f}  life {b['li_life']:.2f}  n_feasible={len(cand)}")
    # runner-ups
    for arch in ['Li-only','Li+Li','Li+VRFB']:
        cand=sorted([r for r in rows if r['arch']==arch and r['EENS_max']<=eps],key=lambda r:r['npv_mean'])[:4]
        for b in cand[1:]: print(f"   {arch:8s} {b['design']:28s} {b['policy']:9s} {b['alloc']:12s} NPV {b['npv_mean']:7.1f} EENS max {b['EENS_max']:.3f}")
json.dump({str(k):{a:{kk:vv for kk,vv in b.items()} for a,b in v.items()} for k,v in SEL.items()},open('g1_selected.json','w'),indent=1,default=float)
print('\n=== feasibility counts per architecture (EENS<=1 / <=10 / <=60 on all seeds; total designs) ===')
for arch in ['Li-only','Li+Li','Li+VRFB']:
    rr=[r for r in rows if r['arch']==arch]; print(arch,sum(r['EENS_max']<=1 for r in rr),sum(r['EENS_max']<=10 for r in rr),sum(r['EENS_max']<=60 for r in rr),len(rr))
