"""G2: held-out validation (seeds 5-9, not used for design selection) and stress conditions for FIXED selected designs."""
import numpy as np, json, time, sys, os
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sim6 import *
P=100; agg=AGG['64']; Ta=np.load('weather/wx_Virginia (PJM).npy')[1]
DES={'Li-only Li7h f0.5':dict(Li=(P,7*P),f1=0.5),'Li-only Li7h f0.6':dict(Li=(P,7*P),f1=0.6),'Li-only Li8h f0.5':dict(Li=(P,8*P),f1=0.5),
     'Li+Li 2+6@0.7 f0.5/0.5':dict(Li=(P,2*P),L2=(0.7*P,6*P,'li'),f1=0.5,f2=0.5),
     'Li+VRFB 2+6@0.5 f0.5/0.8':dict(Li=(P,2*P),L2=(0.5*P,6*P,'rfb'),f1=0.5,f2=0.8),'Li+VRFB 2+6@0.7 f0.5/0.8':dict(Li=(P,2*P),L2=(0.7*P,6*P,'rfb'),f1=0.5,f2=0.8)}
COND={'held-out base':dict(),'lead 2 h':dict(lead=2.0),'no pre-charge (lead 0)':dict(lead=0.0),'consecutive-day events':dict(consec=True),
      'long events 5-6 h':dict(dur=(5,6)),'12 events/yr':dict(n=12),'EOL SOH 0.8':dict(soh=0.8),'import limit 1.1P':dict(gmax=1.1),'deeper cap 0.20':dict(capv=0.20),
      'combined: SOH 0.8 + long + lead 2 h':dict(soh=0.8,dur=(5,6),lead=2.0),
      'lead 2 h + static floor':dict(lead=2.0,policy='static'),'no notice + static floor':dict(lead=0.0,policy='static'),'held-out base, static floor':dict(policy='static')}
WSC={l:win_soon(l) for l in [6.0,2.0,0.0]}
def job(a):
    seed,dn,cn=a; d=DES[dn]; c=COND[cn]
    load=make_load(P,'multi',seed=100+P+seed*1000); pv=make_pv(3.0*P,seed=200+P+seed*1000)
    cap,ev=make_events_custom(c.get('n',8),seed=300+P+seed*1000,dur_range=c.get('dur',(2,6)),consecutive=c.get('consec',False),cap_val=c.get('capv',0.30))
    lead=c.get('lead',6.0)
    res,e,h=run_coupled(P,d,load,pv,cap,PARAMS,agg,Ta,policy=c.get('policy','precharge'),grid_max=c.get('gmax',1.3)*P,lead_h=lead,soh=c.get('soh',1.0),events=ev,ws=WSC[lead])
    return dict(seed=seed,design=dn,cond=cn,EENS=res['EENS'],uns_max=res['uns_max_MW'],npv=e['npv_M'],li_life=e['li_life'],events=res['events'],n_ev=len(ev),
                worst=max(x['ENS_MWh'] for x in res['events']),n_fail10=sum(x['ENS_MWh']>10 for x in res['events']),n_fail1=sum(x['ENS_MWh']>1 for x in res['events']),n_nonzero=sum(x['ENS_MWh']>1e-6 for x in res['events']))
if __name__=='__main__':
    only=sys.argv[1:] ; prev=json.load(open('g2_results.json')) if only else []
    jobs=[(s,dn,cn) for cn in COND for dn in DES for s in range(5,10) if (not only or cn in only)]; print(len(jobs),'jobs',flush=True); t0=time.time(); out=prev
    with Pool(2) as pool:
        for i,r in enumerate(pool.imap_unordered(job,jobs,chunksize=3)):
            out.append(r)
            if i%20==0: print(i,f'{time.time()-t0:.0f}s',r['design'],r['cond'],r['seed'],round(r['EENS'],3),flush=True); json.dump(out,open('g2_results.json','w'),default=float)
    json.dump(out,open('g2_results.json','w'),default=float); print('done',time.time()-t0)
