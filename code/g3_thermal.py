"""G3/G4: climate x thermostat set-point x design, aux coupled; then cost/aging breakeven post-processing on cached dispatch results."""
import numpy as np, json, time, sys, os, pickle
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sim6 import *
P=100; agg=AGG['64']; WS=win_soon(6.0)
CLIM={'Sterling VA (measured TMY)':'wx_Virginia (PJM).npy','Tokyo (measured TMY)':'wx_Japan (Tokyo).npy','NEOM (synthetic TMY)':'wx_Saudi (NEOM).npy',
      'Uppsala (synthetic TMY)':'wx_Sweden (Uppsala).npy','Hyderabad (synthetic TMY)':'wx_India (Hyderabad).npy','Singapore (synthetic TMY)':'wx_Singapore.npy'}
DES={'Li-only Li7h f0.5':dict(Li=(P,7*P),f1=0.5),'Li-only Li7h f0.6':dict(Li=(P,7*P),f1=0.6),
     'Li+Li 2+6@0.7 f0.5/0.5':dict(Li=(P,2*P),L2=(0.7*P,6*P,'li'),f1=0.5,f2=0.5),
     'Li+VRFB 2+6@0.5 f0.5/0.8':dict(Li=(P,2*P),L2=(0.5*P,6*P,'rfb'),f1=0.5,f2=0.8),'Li+VRFB 2+6@0.7 f0.5/0.8':dict(Li=(P,2*P),L2=(0.7*P,6*P,'rfb'),f1=0.5,f2=0.8)}
TSET=[20.0,25.0,30.0,35.0]
def job(a):
    seed,dn,cn,ts=a; Ta=np.load('weather/'+CLIM[cn])[1]
    load=make_load(P,'multi',seed=100+P+seed*1000); pv=make_pv(3.0*P,seed=200+P+seed*1000); cap,ev=make_events(8,seed=300+P+seed*1000)
    res,e,h=run_coupled(P,DES[dn],load,pv,cap,PARAMS,agg,Ta,policy='precharge',grid_max=1.3*P,events=ev,ws=WS,T_set=ts)
    slim={k:v for k,v in res.items() if k not in ('events',)}
    return dict(seed=seed,design=dn,clim=cn,Tset=ts,EENS=res['EENS'],npv=e['npv_M'],li_life=e['li_life'],l2_life=e['l2_life'],m_cal=e['m_cal'],m_cyc=e['m_cyc'],
                hvac_MWh=e['hvac_MWh'],chill_MWh=e['chill_MWh'],hvac_kwth=e['hvac_kwth'],Tcell=e['Tcell'],Tcell_max=e['Tcell_max'],co2=e['co2_kt'],parts=e['parts_M'],res=slim)
if __name__=='__main__':
    jobs=[(s,dn,cn,ts) for cn in CLIM for dn in DES for ts in TSET for s in range(3)]; print(len(jobs),'jobs',flush=True); t0=time.time(); out=[]
    with Pool(2) as pool:
        for i,r in enumerate(pool.imap_unordered(job,jobs,chunksize=3)):
            out.append(r)
            if i%20==0: print(i,f'{time.time()-t0:.0f}s',r['design'],r['clim'],r['Tset'],r['seed'],round(r['npv'],1),round(r['li_life'],2),flush=True)
    pickle.dump(out,open('g3_cache.pkl','wb'))
    json.dump([{k:v for k,v in r.items() if k!='res'} for r in out],open('g3_results.json','w'),default=float); print('done',time.time()-t0)
