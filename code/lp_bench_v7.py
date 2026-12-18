"""Perfect-foresight hourly LP benchmark (lower bound on annual operating cost) for a fixed design and realization.
Compares with the rule-based 1-min dispatch of sim6 -> optimality gap of the rule-based controller."""
import numpy as np, json, sys, os, time
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sim6 import *
P=100; agg=AGG['64']; Ta=np.load('weather/wx_Virginia (PJM).npy')[1]; WS=win_soon(6.0)
H=8760
def hourly(x): return x[:H*60].reshape(H,60).mean(axis=1)
def lp_dispatch(cfg,load_h,pv_h,cap_h,aux_h,p,grid_max):
    LiP,LiE=cfg['Li']; L2=cfg.get('L2'); has=L2 is not None
    P2,E2,kind=(L2 if has else (0.0,0.0,None))
    ec=ed=p['eta_li']**0.5; e2=(p['eta_rfb'] if kind=='rfb' else p['eta_li'])**0.5; pumpf=(p['pump_frac'] if kind=='rfb' else 0.0)
    stby=(p['standby_frac']*P2 if kind=='rfb' else 0.0)
    risk_h=hourly(RISK.astype(float))>0
    # variables per hour: g, c1, d1, c2, d2, u, x  (7) + SOC1_t, SOC2_t (2) -> 9 per hour
    nv=9; n=H*nv
    ig=lambda t:t*nv; ic1=lambda t:t*nv+1; id1=lambda t:t*nv+2; ic2=lambda t:t*nv+3; id2=lambda t:t*nv+4; iu=lambda t:t*nv+5; ix=lambda t:t*nv+6; is1=lambda t:t*nv+7; is2=lambda t:t*nv+8
    c=np.zeros(n); price=p['price_usd_mwh']+p['grid_co2']*p['carbon_usd_t']; deg=p['li_e_usd_kwh']*1e3/(2*p['li_cycle_life'])
    for t in range(H):
        c[ig(t)]=price; c[iu(t)]=p['voll_usd_mwh']; c[ic1(t)]=deg; c[id1(t)]=deg
        if kind=='li': c[ic2(t)]=deg; c[id2(t)]=deg
    Aeq=lil_matrix((3*H,n)); beq=np.zeros(3*H)
    for t in range(H):
        # balance: pv + g + d1 + d2(1-pumpf) + u - c1 - c2(1+pumpf) - x = L + aux + standby
        r=3*t; Aeq[r,ig(t)]=1; Aeq[r,id1(t)]=1; Aeq[r,id2(t)]=1-pumpf; Aeq[r,iu(t)]=1; Aeq[r,ic1(t)]=-1; Aeq[r,ic2(t)]=-(1+pumpf); Aeq[r,ix(t)]=-1
        beq[r]=load_h[t]+aux_h[t]-pv_h[t]+(stby if (risk_h[t] or cap_h[t]<1) else 0.0)
        # SOC1_t = SOC1_{t-1} + ec c1 - d1/ed
        r=3*t+1; Aeq[r,is1(t)]=1; Aeq[r,ic1(t)]=-ec; Aeq[r,id1(t)]=1/ed
        if t>0: Aeq[r,is1(t-1)]=-1
        else: beq[r]=0.5*LiE
        r=3*t+2; Aeq[r,is2(t)]=1; Aeq[r,ic2(t)]=-e2; Aeq[r,id2(t)]=1/e2
        if t>0: Aeq[r,is2(t-1)]=-1
        else: beq[r]=0.5*E2
    bounds=[]
    for t in range(H):
        gmax=(cap_h[t]*load_h[t] if cap_h[t]<1 else grid_max)
        bounds+= [(0,gmax),(0,LiP),(0,LiP),(0,P2),(0,P2),(0,None),(0,None),(0,LiE),(0,E2)]
    # terminal SOC = initial
    A2=lil_matrix((2,n)); b2=np.array([0.5*LiE,0.5*E2]); A2[0,is1(H-1)]=1; A2[1,is2(H-1)]=1
    from scipy.sparse import vstack
    Aeq=vstack([csr_matrix(Aeq),csr_matrix(A2)]); beq=np.concatenate([beq,b2])
    t0=time.time(); r=linprog(c,A_eq=Aeq,b_eq=beq,bounds=bounds,method='highs',options=dict(presolve=True))
    x=r.x; g=x[[ig(t) for t in range(H)]]; u=x[[iu(t) for t in range(H)]]; c1=x[[ic1(t) for t in range(H)]]; d1=x[[id1(t) for t in range(H)]]; c2=x[[ic2(t) for t in range(H)]]; d2=x[[id2(t) for t in range(H)]]
    return dict(status=r.status,obj=r.fun,grid_MWh=g.sum(),EENS=u.sum(),li_thru=(c1+d1).sum(),l2_thru=(c2+d2).sum(),time=time.time()-t0,
                cost_grid=g.sum()*price,cost_uns=u.sum()*p['voll_usd_mwh'],cost_deg=(c1+d1).sum()*deg+((c2+d2).sum()*deg if kind=='li' else 0))
def rule_cost(cfg,res,p):
    price=p['price_usd_mwh']+p['grid_co2']*p['carbon_usd_t']; deg=p['li_e_usd_kwh']*1e3/(2*p['li_cycle_life'])
    kind=cfg.get('L2',(0,0,None))[2] if cfg.get('L2') else None
    return dict(grid_MWh=res['grid_GWh']*1e3,EENS=res['EENS'],li_thru=res['C1']+res['D1'],l2_thru=res['C2']+res['D2'],
                cost_grid=res['grid_GWh']*1e3*price,cost_uns=res['EENS']*p['voll_usd_mwh'],cost_deg=(res['C1']+res['D1'])*deg+((res['C2']+res['D2'])*deg if kind=='li' else 0))
if __name__=='__main__':
    DES={'Li9h f0.5':dict(Li=(P,9*P),f1=0.5),'LiLi2+7@0.7 f1.0/0.6':dict(Li=(P,2*P),L2=(0.7*P,7*P,'li'),f1=1.0,f2=0.6),'H2+6@0.7 f0.5/0.6':dict(Li=(P,2*P),L2=(0.7*P,6*P,'rfb'),f1=0.5,f2=0.6)}
    if len(sys.argv)>1: DES=json.load(open(sys.argv[1]))
    OUT=[]
    for seed in [0,1]:
        load=make_load(P,'multi',seed=100+P+seed*1000); pv=make_pv(3.0*P,seed=200+P+seed*1000); cap,ev=make_events(8,seed=300+P+seed*1000)
        lh=hourly(load); ph=hourly(pv); ch=hourly(cap); ch=np.where(ch<1,0.30,1.0)   # hour counted as event if any event minute (conservative)
        for name,cfg in DES.items():
            res,e,h=run_coupled(P,cfg,load,pv,cap,PARAMS,agg,Ta,policy='precharge',grid_max=1.3*P,events=ev,ws=WS)
            aux=e['aux_h']
            lp=lp_dispatch(cfg,lh,ph,ch,aux,PARAMS,1.3*P); rb=rule_cost(cfg,res,PARAMS)
            tot_lp=lp['cost_grid']+lp['cost_uns']+lp['cost_deg']; tot_rb=rb['cost_grid']+rb['cost_uns']+rb['cost_deg']
            row=dict(seed=seed,design=name,lp=lp,rule=rb,gap_pct=(tot_rb-tot_lp)/tot_lp*100,tot_lp_M=tot_lp/1e6,tot_rb_M=tot_rb/1e6)
            print(f"seed {seed} {name:24s} LP {tot_lp/1e6:7.2f} M$/yr (EENS {lp['EENS']:.2f}) rule {tot_rb/1e6:7.2f} (EENS {rb['EENS']:.2f}) gap {row['gap_pct']:.2f}%  [{lp['time']:.0f}s]",flush=True)
            OUT.append(row)
    json.dump(OUT,open('lp_bench_v7.json','w'),indent=1,default=float)
