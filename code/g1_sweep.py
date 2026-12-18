"""G1: architecture-neutral design/policy sweep, 5 training realizations (seeds 0-4), Sterling VA TMY, T_set 25 C."""
import numpy as np, json, time, sys, os, itertools
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sim6 import *
P=100; agg=AGG['64']; Ta=np.load('weather/wx_Virginia (PJM).npy')[1]; WS=win_soon(6.0)
def designs():
    D=[]
    for h in [7,8,9,10]:
        for f in [0.3,0.4,0.5,0.6,0.7,0.8]:
            for pol in ['precharge','static']:
                D.append(dict(arch='Li-only',name=f'Li{h}h f{f}',cfg=dict(Li=(P,h*P),f1=f),policy=pol,alloc='split'))
    for (e1,e2,p2) in [(2,6,0.7),(2,7,0.7),(1,7,0.7),(3,6,0.7)]:
        for f1 in [0.5,1.0]:
            for f2 in [0.5,0.6,0.7,0.8]:
                D.append(dict(arch='Li+Li',name=f'LiLi{e1}+{e2}@{p2} f{f1}/{f2}',cfg=dict(Li=(P,e1*P),L2=(p2*P,e2*P,'li'),f1=f1,f2=f2),policy='precharge',alloc='split'))
    for f2 in [0.5,0.6,0.7,0.8]:
        D.append(dict(arch='Li+Li',name=f'LiLi2+6@0.7 f1.0/{f2} resv',cfg=dict(Li=(P,2*P),L2=(0.7*P,6*P,'li'),f1=1.0,f2=f2),policy='precharge',alloc='reserve_only'))
    for (e1,e2,p2) in [(2,6,0.7),(2,7,0.7),(1,7,0.7),(2,6,0.5),(2,8,0.7),(3,6,0.7)]:
        for f1 in [0.5,1.0]:
            for f2 in [0.5,0.6,0.7,0.8]:
                D.append(dict(arch='Li+VRFB',name=f'H{e1}+{e2}@{p2} f{f1}/{f2}',cfg=dict(Li=(P,e1*P),L2=(p2*P,e2*P,'rfb'),f1=f1,f2=f2),policy='precharge',alloc='split'))
    for f2 in [0.5,0.6,0.7,0.8]:
        D.append(dict(arch='Li+VRFB',name=f'H2+6@0.7 f0.5/{f2} static',cfg=dict(Li=(P,2*P),L2=(0.7*P,6*P,'rfb'),f1=0.5,f2=f2),policy='static',alloc='split'))
    return D
def job(args):
    seed,d=args
    load=make_load(P,'multi',seed=100+P+seed*1000); pv=make_pv(3.0*P,seed=200+P+seed*1000); cap,ev=make_events(8,seed=300+P+seed*1000)
    res,e,h=run_coupled(P,d['cfg'],load,pv,cap,PARAMS,agg,Ta,policy=d['policy'],grid_max=1.3*P,events=ev,ws=WS,alloc=d['alloc'])
    return dict(seed=seed,arch=d['arch'],design=d['name'],policy=d['policy'],alloc=d['alloc'],EENS=res['EENS'],uns_max=res['uns_max_MW'],npv=e['npv_M'],
                li_life=e['li_life'],l2_life=e['l2_life'],m_cal=e['m_cal'],hvac_MWh=e['hvac_MWh'],chill_MWh=e['chill_MWh'],aux_GWh=res['aux_GWh'],pump_GWh=res['pump_GWh'],
                grid_GWh=res['grid_GWh'],li_EFC=res['li_EFC'],l2_EFC=res['l2_EFC'],soc1_mean=res['soc1_mean'],soc2_mean=res['soc2_mean'],co2=e['co2_kt'],co2_op=e['co2_op_kt'],
                capex=e['capex_M'],parts=e['parts_M'],lcos=(None if e['lcos'] is None else {k:v for k,v in e['lcos'].items()}),events=res['events'],
                precharge_MWh=res['precharge_MWh'],iter=h,Tcell=e['Tcell'],hvac_kwth=e['hvac_kwth'])
if __name__=='__main__':
    D=designs(); jobs=[(s,d) for s in range(5) for d in D]; print(len(D),'designs',len(jobs),'jobs',flush=True)
    t0=time.time(); out=[]
    with Pool(2) as pool:
        for i,r in enumerate(pool.imap_unordered(job,jobs,chunksize=4)):
            out.append(r)
            if i%20==0: print(i,f'{time.time()-t0:.0f}s',r['design'],r['seed'],round(r['EENS'],2),round(r['npv'],1),flush=True); json.dump(out,open('g1_results.json','w'),default=float)
    json.dump(out,open('g1_results.json','w'),default=float); print('done',time.time()-t0)
