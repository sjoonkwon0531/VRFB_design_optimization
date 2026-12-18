"""G5: event-level screening ratios with corrected definitions, validated against simulated ENS.
 chi_E = deliverable protected energy at event start / event deficit, deficit d(t)=[(1-cap)L(t)+aux(t)-PV(t)]^+  (corrected S18)
 chi_E_old = same with (1-cap)(L-PV)^+ (v3 Eq. S18, for comparison)
 chi_P = (P1+P2)/max_t d(t)
 chi_R = refill capacity in lead window / reserve shortfall at lead start  (shortfall form, Major 3.2)"""
import numpy as np, json, sys, os, time
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sim6 import *
P=100; agg=AGG['64']; Ta=np.load('weather/wx_Virginia (PJM).npy')[1]; LEAD=6.0; WS=win_soon(LEAD)
DES={'Li-only Li7h f0.5':dict(Li=(P,7*P),f1=0.5),'Li-only Li7h f0.4':dict(Li=(P,7*P),f1=0.4),'Li-only Li7h f0.6':dict(Li=(P,7*P),f1=0.6),
     'Li+Li 2+4@0.7 f0.5/0.8':dict(Li=(P,2*P),L2=(0.7*P,4*P,'li'),f1=0.5,f2=0.8),
     'Li+VRFB 3+4@0.5 f0.5/0.9':dict(Li=(P,3*P),L2=(0.5*P,4*P,'rfb'),f1=0.5,f2=0.9),'Li+VRFB 3+3@0.5 f0.5/0.9':dict(Li=(P,3*P),L2=(0.5*P,3*P,'rfb'),f1=0.5,f2=0.9),
     'Li+VRFB 2+6@0.7 f0.5/0.8':dict(Li=(P,2*P),L2=(0.7*P,6*P,'rfb'),f1=0.5,f2=0.8)}
OUT=[]
for seed in range(10):
    load=make_load(P,'multi',seed=100+P+seed*1000); pv=make_pv(3.0*P,seed=200+P+seed*1000); cap,ev=make_events(8,seed=300+P+seed*1000)
    for dn,cfg in DES.items():
        # coupled run to get aux, then trace run
        res0,e0,h=run_coupled(P,cfg,load,pv,cap,PARAMS,agg,Ta,policy='precharge',grid_max=1.3*P,events=ev,ws=WS)
        aux=e0['aux_h']
        r=simulate(P,cfg,load,pv,cap,PARAMS,policy='precharge',grid_max=1.3*P,aux_h=aux,trace=True,events=ev,ws=WS)
        LiP,LiE=cfg['Li']; L2=cfg.get('L2'); has=L2 is not None; P2,E2,kind=(L2 if has else (0,0,None))
        ed=PARAMS['eta_li']**0.5; ed2=((PARAMS['eta_rfb'] if kind=='rfb' else PARAMS['eta_li'])**0.5) if has else 1.0
        pumpf=PARAMS['pump_frac'] if kind=='rfb' else 0.0
        for (st,d) in ev:
            d=min(d,N-st); sl=slice(st,st+d); a=np.array([aux[min((st+i)//60,8759)] for i in range(d)])
            dnew=np.clip((1-cap[sl])*load[sl]+a-pv[sl],0,None); dold=(1-cap[sl])*np.clip(load[sl]-pv[sl],0,None)
            Edef=dnew.sum()*DT_H; Edef_old=dold.sum()*DT_H
            s1=r['soc1_tr'][st-1]; s2=(r['soc2_tr'][st-1] if has else 0.0)
            deliv=s1*ed+s2*ed2*(1-pumpf)
            chiE=deliv/Edef if Edef>0 else np.inf; chiE_old=deliv/Edef_old if Edef_old>0 else np.inf
            chiP=(LiP+P2*(1-pumpf))/dnew.max() if dnew.max()>0 else np.inf
            # refill ratio: shortfall at lead start vs refill capacity over lead (headroom-limited), both layers, in charge-side energy
            ls=max(st-int(LEAD*60),0); target=cfg.get('f1',0)*LiE+cfg.get('f2',0)*E2
            E_ls=r['soc1_tr'][ls-1]+(r['soc2_tr'][ls-1] if has else 0.0) if ls>0 else 0.5*(LiE+E2)
            short=max(target-E_ls,0.0)
            head=np.clip(1.3*P-load[ls:st]-np.array([aux[min((ls+i)//60,8759)] for i in range(st-ls)])+pv[ls:st],0,None)   # import headroom net of load
            pch=LiP+P2; refill=(np.minimum(head,pch)*DT_H).sum()*(PARAMS['eta_li']**0.5)   # charge-side, Li efficiency as upper bound
            chiR=refill/short if short>1e-6 else np.inf
            ENS=r['uns_tr'][sl].sum()*DT_H
            OUT.append(dict(seed=seed,design=dn,start_day=st/1440,dur_h=d/60,pv_mean=float(pv[sl].mean()),Edef=Edef,Edef_old=Edef_old,deliv=deliv,chiE=chiE,chiE_old=chiE_old,chiP=chiP,
                            short_MWh=short,refill_MWh=refill,chiR=chiR,ENS=ENS,uns_max=float(r['uns_tr'][sl].max()),soc1=s1/LiE,soc2=(s2/E2 if has else None)))
    print('seed',seed,'done',flush=True)
json.dump(OUT,open('g5_ratios_v7.json','w'),default=float)
import collections
print('\n=== ratio vs outcome (all designs, 10 seeds) ===')
n=len(OUT); fail=[o for o in OUT if o['ENS']>1e-6]
print('events',n,'with ENS>0:',len(fail))
print('ENS>0 & chiE<1:',sum(o['chiE']<1 for o in fail),' ENS>0 & chiE>=1:',sum(o['chiE']>=1 for o in fail))
print('ENS=0 & chiE<1:',sum(o['chiE']<1 for o in OUT if o['ENS']<=1e-6))
print('min chiE among ENS=0:',min(o['chiE'] for o in OUT if o['ENS']<=1e-6),' max chiE among ENS>0:',max((o['chiE'] for o in fail),default=None))
print('chiP min:',min(o['chiP'] for o in OUT))
day=[o for o in OUT if o['pv_mean']>5]; print('daytime events:',len(day),' mean Edef_new/Edef_old:',np.mean([o['Edef']/o['Edef_old'] for o in day]))
