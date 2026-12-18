
"""Campaign driver for the revision: runs job specs through sim6.run_coupled and appends one JSON line per job."""
import numpy as np, json, sys, os, time, pickle, hashlib
from multiprocessing import Pool
PKG=os.environ['PKG']; RES=os.environ['RESDIR']; sys.path.insert(0,os.path.join(PKG,'code')); os.chdir(PKG)
from sim6 import *
TEX={'64':np.load(os.path.join(PKG,'code','texture_multi.npy')),'1':np.load(os.path.join(PKG,'code','texture_sync.npy'))}
def tex_for(K):
    if K in TEX: return TEX[K]
    t=TEX['64']; m=t.mean(); return m+(t-m)*AGG[K]['std']/AGG['64']['std']      # scale 1-min deviation by Table S1 std ratio
def make_load_tex(P_nom,tex,seed):
    # identical to sim2.make_load except that the texture array is passed in
    r=np.random.default_rng(seed)
    reps=N//len(tex)+2; tiled=np.concatenate([np.roll(tex,r.integers(0,len(tex))) for _ in range(reps)])[:N]
    t_h=np.arange(N)*DT_H; day=t_h/24
    base=0.72; diurnal=0.06*np.sin(2*np.pi*(day-0.25)); weekly=-0.04*(((t_h//24)%7)>=5)
    regime=np.zeros(N); i=0; st=0
    while i<N:
        d=int(r.exponential(6*60)); regime[i:i+d]=r.uniform(0.04,0.09)*(1 if st else -1); i+=d; st^=1
    L=P_nom*(base+diurnal+weekly+regime)*tiled
    return np.clip(L,0.30*P_nom,1.05*P_nom)
def ws_random(lo,hi,seed):
    r=np.random.default_rng(seed); ws=np.zeros(N,bool)
    starts=np.nonzero(RISK & ~np.roll(RISK,1))[0]
    for i in starts:
        n=int(r.uniform(lo,hi)*60); ws[max(i-n,0):i]=True
    ws&=~RISK; return ws
_WS={}
def ws_fixed(lead):
    if lead not in _WS: _WS[lead]=win_soon(lead)
    return _WS[lead]
def jid(j): return hashlib.sha1(json.dumps(j,sort_keys=True).encode()).hexdigest()[:16]
def job(j):
    t0=time.time(); P=j.get('P',100); seed=j['seed']; d=j['d']; K=str(j.get('K','64')); agg=AGG[K]
    p=dict(PARAMS); p.update(j.get('pmods',{})); pvm=j.get('pv_mult',3.0); p['pv_mwp_per_mw']=pvm
    sc=P/100.0
    load=make_load_tex(100,tex_for(K),100+100+seed*1000)*sc
    if pvm==0: pv=np.zeros(N)
    elif j.get('pv_src','synth')=='synth': pv=make_pv(pvm*100,seed=200+100+seed*1000)*sc
    else: pv=np.repeat(np.load(f"weather/wx_{j['pv_src']}.npy")[0],60)[:N]*pvm*P
    pv=pv*j.get('pv_scale',1.0)
    ev=j.get('ev',{}); dur=tuple(ev.get('dur',(2,6))); capv=ev.get('capv',0.30)
    cap,evl=make_events_custom(ev.get('n',8),seed=300+100+seed*1000,dur_range=dur,consecutive=ev.get('consec',False),cap_val=capv)
    if ev.get('n_any',0):
        r=np.random.default_rng(700+seed*1000)
        for _ in range(ev['n_any']):
            s=int(r.integers(0,N-13*60)); dd=int(r.uniform(*dur)*60); cap[s:s+dd]=capv; evl.append((s,dd))
    cfg=dict(Li=(d.get('p1',1.0)*P,d['e1']*P),f1=d.get('f1',0.0))
    if 'e2' in d: cfg['L2']=(d['p2']*P,d['e2']*P,d['kind']); cfg['f2']=d.get('f2',0.0)
    Ta=np.load(f"weather/wx_{j.get('clim','Virginia (PJM)')}.npy")[1]
    lead=j.get('lead',6.0)
    ws=ws_random(j['lead_rand'][0],j['lead_rand'][1],400+seed*1000) if 'lead_rand' in j else ws_fixed(lead)
    res,e,h=run_coupled(P,cfg,load,pv,cap,p,agg,Ta,policy=j.get('policy','precharge'),grid_max=j.get('gmax',1.3)*P,lead_h=lead,
                        T_set=j.get('T_set',25.0),q_max=j.get('q_max'),soh=j.get('soh',1.0),alloc=j.get('alloc','split'),events=evl,ws=ws)
    evs=res['events']; i=jid(j)
    out=dict(id=i,job=j,EENS=res['EENS'],uns_max=res['uns_max_MW'],npv=e['npv_M'],li_life=e['li_life'],l2_life=e['l2_life'],m_cal=e['m_cal'],m_cyc=e['m_cyc'],
             hvac_MWh=e['hvac_MWh'],chill_MWh=e['chill_MWh'],hvac_kwth=e['hvac_kwth'],Tcell=e['Tcell'],aux_GWh=res['aux_GWh'],pump_GWh=res['pump_GWh'],
             grid_GWh=res['grid_GWh'],curt_GWh=res['curt_GWh'],li_EFC=res['li_EFC'],l2_EFC=res['l2_EFC'],soc1_mean=res['soc1_mean'],soc2_mean=res['soc2_mean'],
             co2=e['co2_kt'],co2_op=e['co2_op_kt'],capex=e['capex_M'],parts=e['parts_M'],precharge_MWh=res['precharge_MWh'],load_mean=res['load_mean'],
             n_ev=len(evs),worst=max(x['ENS_MWh'] for x in evs),n_fail1=sum(x['ENS_MWh']>1 for x in evs),n_nonzero=sum(x['ENS_MWh']>1e-6 for x in evs),
             events=[dict(day=x['start_day'],hour=x['hour'],dur=x['dur_h'],ENS=x['ENS_MWh'],soc1=x['soc1_start'],soc2=x['soc2_start'],pv=x['pv_mean'],load=x['load_mean']) for x in evs],
             iter=h,sec=time.time()-t0)
    if j.get('save'):
        slim={k:v for k,v in res.items() if k!='events'}
        pickle.dump(dict(job=j,cfg=cfg,P=P,K=K,clim=j.get('clim','Virginia (PJM)'),res=slim),open(os.path.join(RES,i+'.pkl'),'wb'))
    return out
if __name__=='__main__':
    jobs=json.load(open(sys.argv[1])); outp=sys.argv[2]
    done=set(); good=[]
    if os.path.exists(outp):
        for l in open(outp):
            try: done.add(json.loads(l)['id']); good.append(l if l.endswith('\n') else l+'\n')
            except Exception: pass
        open(outp,'w').writelines(good)
    todo=[j for j in jobs if jid(j) not in done]; print(len(jobs),'jobs',len(todo),'to run',flush=True); t0=time.time()
    with Pool(int(os.environ.get('NPROC','4'))) as pool, open(outp,'a') as f:
        for k,r in enumerate(pool.imap_unordered(job,todo,chunksize=2)):
            f.write(json.dumps(r,default=float)+'\n'); f.flush()
            if k%50==0: print(k,f'{time.time()-t0:.0f}s',r['job'].get('tag'),r['job']['d'],round(r['EENS'],3),round(r['npv'],1),flush=True)
    print('done',len(todo),f'{time.time()-t0:.0f}s',flush=True)
