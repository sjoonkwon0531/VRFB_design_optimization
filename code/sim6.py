"""
sim6.py — v4 (second-revision) unified dispatch / thermal / aging / economics core.
Changes vs sim4.py (v3):
  * architecture-neutral two-layer dispatch: layer 2 may be VRFB ('rfb') or a second Li bank ('li'); both layers get
    free reserve fractions (f1, f2), whole-stack protection and refill within interconnection headroom.
  * auxiliary power (VRFB pumps, Li HVAC, VRFB chiller) enters the power balance every step and must be served within
    the same import cap during events  (reviewer Major 4.2).
  * cell heat uses one-way efficiencies with a cell/PCS split (reviewer Major 4.1); HVAC capacity is finite and costed.
  * LFP calendar ageing: linear proxy with SOC- and T-multipliers taken from the exponential-SOC / Arrhenius fit of
    Ali et al. 2023 (Front. Energy Res. 11:1108269, Table 3, fitted on Naumann 2018 and other public LFP data).
  * end-of-life SOH option (usable energy scaled), event-level logs, configurable lead time for pre-charge.
All units: MW, MWh, hours, USD.
"""
import numpy as np, json, sys, os
W=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,W)
from sim2 import make_load, make_events, PARAMS as P0, AGG, N, DT_H, RISK
from sim import make_pv

PARAMS=dict(P0); PARAMS.update(eta_rfb=0.78, eta_pcs=0.97, hvac_usd_kwth=300.0, hvac_kwth_per_mwh=6.0,
                              li_cal_fade=0.02, li_cycle_life=4000.0, rf_chill_frac_hot=0.044)
AGING=dict(a2=1.317, b2=-3492.0, T_ref=298.15, SOC_ref=0.5)      # Ali et al. 2023 Table 3 (LFP): exp(a2*SOC)*exp(b2/T)

def win_soon(lead_h):
    n=int(lead_h*60); ws=np.zeros(N,bool)
    idx=np.nonzero(RISK)[0]
    for i in idx:
        lo=max(i-n,0); ws[lo:i]=True
    ws&=~RISK
    return ws

def make_events_custom(n, seed, dur_range=(2,6), consecutive=False, cap_val=0.30):
    """events inside risk windows; consecutive=True forces pairs on consecutive days."""
    r=np.random.default_rng(seed); cap=np.ones(N); idx=np.nonzero(RISK)[0]; ev=[]
    k=0
    while len(ev)<n:
        s=int(r.choice(idx)); d=int(r.uniform(*dur_range)*60); d=min(d,N-s); cap[s:s+d]=cap_val; ev.append((s,d))   # v7: an event that would pass the year end is logged with its simulated duration
        if consecutive and len(ev)<n:
            s2=s+1440
            if s2+d<N and RISK[s2]:
                cap[s2:s2+d]=cap_val; ev.append((s2,d))
    return cap,ev

def simulate(P_nom,cfg,load,pv,cap,p,policy='precharge',grid_max=None,lead_h=6.0,aux_h=None,soh=1.0,
             alloc='split',kappa=0.0,trace=False,events=None,ws=None):
    """cfg = dict(Li=(P1,E1), L2=(P2,E2,kind) or None, f1=reserve fraction of Li energy, f2=reserve fraction of layer-2 energy)
       policy: 'static' (floors always) | 'precharge' (floors in risk windows + lead; grid refill in lead within headroom) | 'none'
       aux_h : 8760 hourly auxiliary electric load (MW) from thermal model (HVAC, chiller); pumps computed internally.
       soh   : usable-energy fraction of nominal (1.0 BOL, 0.8 EOL)."""
    LiP,LiE=cfg['Li']; LiE=LiE*soh
    L2=cfg.get('L2'); has=L2 is not None
    if has: P2,E2,kind=L2; E2=E2*(soh if kind=='li' else 1.0)
    else: P2,E2,kind=0.0,0.0,None
    f1=cfg.get('f1',0.0); f2=cfg.get('f2',0.0)
    ec=ed=p['eta_li']**0.5
    if kind=='rfb': ec2=ed2=p['eta_rfb']**0.5; pumpf=p['pump_frac']; stby=p['standby_frac']
    else: ec2=ed2=p['eta_li']**0.5; pumpf=0.0; stby=0.0
    soc1=0.5*LiE; soc2=0.5*E2; tau=p['tau_split_min']; a=np.exp(-1/tau); s=0.0
    gm=grid_max if grid_max else 1.3*P_nom
    if ws is None: ws=win_soon(lead_h)
    grid=np.zeros(N); uns=np.zeros(N); C1=D1=C2=D2=0.0; pumpE=0.0; curt=0.0; pcE=0.0
    tr1=np.zeros(N); tr2=np.zeros(N); p1_tr=np.zeros(N); p2_tr=np.zeros(N); auxE=0.0
    for k in range(N):
        aux=(aux_h[k//60] if aux_h is not None else 0.0)
        inwin=RISK[k]; soon=ws[k]; ev=cap[k]<1.0
        prot=(policy=='static') or (policy=='precharge' and (inwin or soon))
        fl1=(f1*LiE if (prot and not ev) else 0.0); fl2=(f2*E2 if (prot and not ev) else 0.0)
        # pumps: hot standby in windows/events or when active (decided on previous-step activity for causality)
        p2=0.0
        net=pv[k]-load[k]-aux
        if has:
            sp=s; s=a*s+(1-a)*net
            if alloc=='split':
                want=s+kappa*tau*(s-sp)
                if net>0: want+=(soc1-0.5*LiE)/LiE*0.8*LiP
                want=min(want,max(net,0.0)) if want>0 else want
                if ev and want<0: want=-min(-want,max(-net-cap[k]*load[k],0.0))   # v7 fix: in events layer 2 covers only the need above the permitted import (Eq. S15)
            else:  # reserve_only: layer 2 charges from surplus only, discharges only in events
                want=max(net,0.0) if net>0 else 0.0
            if want>0: p2=min(want,P2,(E2-soc2)/(DT_H*ec2)); soc2+=p2*ec2*DT_H; C2+=p2*DT_H
            else: p2=-min(-want,P2,max(soc2-fl2,0.0)*ed2/DT_H); soc2+=p2/ed2*DT_H; D2+=-p2*DT_H
            hot=(abs(p2)>0.02*P2) or inwin or ev
            ppump=pumpf*abs(p2)+(stby*P2 if hot else 0.0); pumpE+=ppump*DT_H
            res=net-p2-ppump
        else: res=net
        if res>0:
            p1=min(res,LiP,(LiE-soc1)/(DT_H*ec)); soc1+=p1*ec*DT_H; C1+=p1*DT_H; curt+=(res-p1)*DT_H; g=0.0
        else:
            need=-res; gmax=(cap[k]*load[k] if ev else gm)
            if ev:   # instructed curtailment: use the permitted import cap*L first, storage covers the remainder (Eq. S15)
                g=min(need,gmax); need-=g; gmax-=g
            else: g=0.0
            p1=-min(need,LiP,max(soc1-fl1,0.0)*ed/DT_H); soc1+=p1/ed*DT_H; D1+=-p1*DT_H
            short=need+p1
            if short<=gmax: g+=short
            else:
                g+=gmax; short-=gmax
                if has:
                    extra=min(short/(1-pumpf),max(P2-abs(p2),0.0),max(soc2-0.0,0.0)*ed2/DT_H)   # extra discharge nets its own pump draw
                    if extra>0: soc2-=extra/ed2*DT_H; D2+=extra*DT_H; short-=extra*(1-pumpf); p2-=extra; pumpE+=pumpf*extra*DT_H
                uns[k]=short
        # pre-charge / refill from grid within headroom, in lead window and outside events
        if ((policy=='precharge' and soon) or policy=='static') and not ev:   # static: reserve restored from grid whenever below floor
            head=max(gm-g,0.0)
            if has and soc2<f2*E2:
                pc=min(max(P2-abs(p2),0.0),(f2*E2-soc2)/(DT_H*ec2),head/(1+pumpf)); soc2+=pc*ec2*DT_H; g+=pc*(1+pumpf); C2+=pc*DT_H; pcE+=pc*DT_H; head-=pc*(1+pumpf)
                pumpE+=pumpf*pc*DT_H   # pre-charge pump power drawn from grid within the same headroom
            if soc1<f1*LiE:
                pc=min(max(LiP-abs(p1),0.0),(f1*LiE-soc1)/(DT_H*ec),head); soc1+=pc*ec*DT_H; g+=pc; C1+=pc*DT_H; pcE+=pc*DT_H
        grid[k]=g; tr1[k]=soc1; tr2[k]=soc2; p1_tr[k]=p1; p2_tr[k]=p2; auxE+=aux*DT_H
    dE=(soc1-0.5*LiE)+(soc2-0.5*E2)
    out=dict(load_GWh=load.sum()*DT_H/1e3, grid_GWh=(grid.sum()*DT_H-dE)/1e3, aux_GWh=auxE/1e3,
        C1=C1,D1=D1,C2=C2,D2=D2, li_EFC=(C1+D1)/(2*LiE), l2_EFC=((C2+D2)/(2*E2) if has else 0.0),
        pump_GWh=pumpE/1e3, EENS=float(uns.sum()*DT_H), uns_max_MW=float(uns.max()), curt_GWh=curt/1e3,
        li_dod=float(np.clip(2*np.sqrt(2)*tr1.std()/LiE,0.05,1.0)), l2_dod=(float(np.clip(2*np.sqrt(2)*tr2.std()/E2,0.05,1.0)) if has else 0.0),
        load_mean=float(load.mean()), precharge_MWh=pcE, soc1_mean=float(tr1.mean()/LiE), soc2_mean=(float(tr2.mean()/E2) if has else 0.0),
        soc1_h=tr1.reshape(-1,60).mean(axis=1)[:8760]/LiE, soc2_h=(tr2.reshape(-1,60).mean(axis=1)[:8760]/E2 if has else None),
        p1_h=np.abs(p1_tr).reshape(-1,60).mean(axis=1)[:8760], p1c_h=np.clip(p1_tr,0,None).reshape(-1,60).mean(axis=1)[:8760],
        p1d_h=np.clip(-p1_tr,0,None).reshape(-1,60).mean(axis=1)[:8760],
        p2c_h=(np.clip(p2_tr,0,None).reshape(-1,60).mean(axis=1)[:8760] if has else None),
        p2d_h=(np.clip(-p2_tr,0,None).reshape(-1,60).mean(axis=1)[:8760] if has else None))
    if events is not None:
        logs=[]
        for (st,d) in events:
            sl=slice(st,st+d); u=uns[sl]
            logs.append(dict(start_day=st/1440, hour=(st%1440)/60, dur_h=d/60, ENS_MWh=float(u.sum()*DT_H), uns_max_MW=float(u.max()),
                             uns_min=int((u>1e-6).sum()), soc1_start=float(tr1[st-1]/LiE if st>0 else 0.5), soc2_start=(float(tr2[st-1]/E2) if has and st>0 else None),
                             pv_mean=float(pv[sl].mean()), load_mean=float(load[sl].mean()), aux_mean=float(np.mean([aux_h[min((st+i)//60,len(aux_h)-1)] for i in range(0,d,60)]) if aux_h is not None else 0.0),
                             grid_mean=float(grid[sl].mean())))
        out['events']=logs
    if trace: out.update(soc1_tr=tr1,soc2_tr=tr2,grid_tr=grid,uns_tr=uns)
    return out

# ---------------- thermal (lumped container, one-way loss split) ----------------
def li_thermal(p_c_h,p_d_h,E_MWh,T_amb_h,p,T_set=25.0,UA_per_MWh=17.5,C_per_MWh=5.0e6,COP0=3.5,q_max_kw_per_mwh=None,warm=True,T_min=15.0,COP_heat=1.0):
    """Cell heat = (1-eta_c,cell) P_c + (1/eta_d,cell - 1) P_d, with eta_cell = sqrt(eta_rt)/eta_pcs (PCS loss rejected outside).
       Finite cooling capacity q_max (kW_th per MWh); T may exceed T_set when capacity binds. Warm-up: one extra year."""
    eta_cell=p['eta_li']**0.5/p['eta_pcs']
    Q=((1-eta_cell)*p_c_h+(1/eta_cell-1)*p_d_h)*1e6      # W
    UA=UA_per_MWh*E_MWh; C=C_per_MWh*E_MWh; qmax=(q_max_kw_per_mwh*E_MWh*1e3 if q_max_kw_per_mwh else np.inf)
    T=T_amb_h[0]; Tc=np.zeros(8760); Qh=np.zeros(8760); Qheat=np.zeros(8760)
    for rep in range(2 if warm else 1):
        for h in range(8760):
            Ta=T_amb_h[h]; Tfree=T+3600.0/C*(Q[h]+UA*(Ta-T))
            if Tfree>T_set:
                need=(Tfree-T_set)*C/3600.0; q=min(need,qmax); Qh[h]=q; Qheat[h]=0.0; T=Tfree-q*3600.0/C
            elif Tfree<T_min:
                qh=min((T_min-Tfree)*C/3600.0,qmax); Qheat[h]=qh; Qh[h]=0.0; T=Tfree+qh*3600.0/C
            else: Qh[h]=0.0; Qheat[h]=0.0; T=Tfree
            Tc[h]=T
    COP=np.clip(COP0-0.05*(T_amb_h-25.0),2.0,4.5); hvac_h=(Qh/COP+Qheat/COP_heat)/1e6      # MW electric (cooling + heating)
    return dict(T_cell=Tc,hvac_h=hvac_h,hvac_MWh=float(hvac_h.sum()),cool_MWh=float((Qh/COP).sum()/1e6),heat_MWh=float((Qheat/COP_heat).sum()/1e6),
                Tmean=float(Tc.mean()),Tmax=float(Tc.max()),Tmin=float(Tc.min()),q_peak_kw=float(max(Qh.max(),Qheat.max())/1e3),loss_MWh=float(Q.sum()/1e6))

def rf_chiller_h(p2c_h,p2d_h,T_amb_h,p,T_set=35.0,COP0=3.5):
    """VRFB electrolyte chiller: stack heat = one-way losses; only rejected by chiller when ambient is warm (fraction (Ta-15)/(Tset-15))."""
    eta2=p['eta_rfb']**0.5
    Q=((1-eta2)*p2c_h+(1/eta2-1)*p2d_h)                  # MW_th
    hot=np.clip((T_amb_h-15)/(T_set-15),0,1); COP=np.clip(COP0-0.05*(T_amb_h-25.0),2.0,4.5)
    ch=Q*hot/COP
    return dict(chill_h=ch,chill_MWh=float(ch.sum()))

# ---------------- ageing (LFP-informed simplified proxy) ----------------
def cal_mult(soc_h,T_cell_h):
    """calendar-rate multiplier relative to 25 C / 50 % SOC: exp(a2 (SOC-0.5)) * exp(b2 (1/T - 1/Tref)), hourly-averaged."""
    Tk=T_cell_h+273.15
    m=np.exp(AGING['a2']*(soc_h-AGING['SOC_ref']))*np.exp(AGING['b2']*(1/Tk-1/AGING['T_ref']))
    return float(m.mean())
def cyc_mult(T_cell_h):
    return float(np.mean(np.clip(1+0.03*(T_cell_h-25),0.7,1.8)))
def li_life(EFC,dod,efc_fast,dod_fast,m_cal,m_cyc,p):
    fade=0.2*(EFC*(dod/0.8)**0.5+efc_fast*(dod_fast/0.8)**0.5)/p['li_cycle_life']*m_cyc+p['li_cal_fade']*m_cal
    return 0.2/fade

# ---------------- economics ----------------
def econ(P_nom,cfg,res,p,agg,T_amb_h,T_set=25.0,q_max=None,rf_Tset=35.0,scale_cost=True,rf_mult=1.0,voll=True,age_mult=1.0,th_cache=None):
    """age_mult scales both Li calendar and cycle fade rates (uncertainty lever). th_cache: optional dict to reuse thermal results."""
    if age_mult!=1.0: p=dict(p); p['li_cal_fade']=p['li_cal_fade']*age_mult; p['li_cycle_life']=p['li_cycle_life']/age_mult
    LiP,LiE=cfg['Li']; L2=cfg.get('L2'); has=L2 is not None
    if has: P2,E2,kind=L2
    else: P2,E2,kind=0.0,0.0,None
    r=p['disc']; T=p['years']; sc=P_nom/100; A=sum(1/(1+r)**y for y in range(1,T+1)); d=lambda v,y:v/(1+r)**y
    # --- thermal & ageing for Li layer 1 ---
    key=('th1',T_set,q_max)
    if th_cache is not None and key in th_cache: th1=th_cache[key]
    else:
        th1=li_thermal(res['p1c_h'],res['p1d_h'],LiE,T_amb_h,p,T_set=T_set,q_max_kw_per_mwh=q_max)
        if th_cache is not None: th_cache[key]=th1
    mc1=cal_mult(res['soc1_h'],th1['T_cell']); my1=cyc_mult(th1['T_cell'])
    efc_fast=agg['thr_kWh_kW_day']*res['load_mean']*365/LiE; dod_fast=float(np.clip(agg['E_buf_Wh_kW']*res['load_mean']*1e-3/LiE,0.005,1))  # v7 unit fix: Wh/kW x MW = kWh; 1e-3 converts to MWh
    life1=li_life(res['li_EFC'],res['li_dod'],efc_fast,dod_fast,mc1,my1,p)
    hvac_MWh=th1['hvac_MWh']; hvac_kwth=th1['q_peak_kw']; aux_h=th1['hvac_h'].copy()
    # --- layer 2 ---
    chill_MWh=0.0; life2=None; mc2=my2=None; th2=None
    if has and kind=='li':
        key2=('th2',T_set,q_max)
        if th_cache is not None and key2 in th_cache: th2=th_cache[key2]
        else:
            th2=li_thermal(res['p2c_h'],res['p2d_h'],E2,T_amb_h,p,T_set=T_set,q_max_kw_per_mwh=q_max)
            if th_cache is not None: th_cache[key2]=th2
        mc2=cal_mult(res['soc2_h'],th2['T_cell']); my2=cyc_mult(th2['T_cell'])
        life2=li_life(res['l2_EFC'],res['l2_dod'],0.0,0.0,mc2,my2,p); hvac_MWh+=th2['hvac_MWh']; hvac_kwth+=th2['q_peak_kw']; aux_h+=th2['hvac_h']
    elif has and kind=='rfb':
        ch=rf_chiller_h(res['p2c_h'],res['p2d_h'],T_amb_h,p,T_set=rf_Tset); chill_MWh=ch['chill_MWh']; aux_h+=ch['chill_h']
    # --- capex ---
    li_capex=(LiE*1e3*p['li_e_usd_kwh']+LiP*1e3*p['li_p_usd_kw'])*(sc**(p['beta_li']-1) if scale_cost else 1)
    l2_capex=0.0; rf_stack=rf_elec=0.0
    if has and kind=='li': l2_capex=(E2*1e3*p['li_e_usd_kwh']+P2*1e3*p['li_p_usd_kw'])*(sc**(p['beta_li']-1) if scale_cost else 1)
    if has and kind=='rfb':
        rf_stack=P2*1e3*p['rf_stack_usd_kw']*(sc**(p['beta_rf_stack']-1) if scale_cost else 1)*rf_mult; rf_elec=E2*1e3*p['rf_elec_usd_kwh']*rf_mult
        rf_tank=E2*1e3*p['rf_tank_usd_kwh']*(sc**(p['beta_rf_tank']-1) if scale_cost else 1)*rf_mult; l2_capex=rf_stack+rf_elec+rf_tank
    hvac_capex=hvac_kwth*p['hvac_usd_kwth']
    pv_capex=p['pv_mwp_per_mw']*P_nom*1e3*p['pv_usd_kw']*(sc**(p['beta_pv']-1) if scale_cost else 1)
    # --- replacements ---
    def repl_sched(life):
        out=[]; t=life
        while t<T: out.append(t); t+=life
        return out
    rep1=repl_sched(life1); li_repl=sum(d(LiE*1e3*p['li_e_usd_kwh']*(1-p['li_cost_decline'])**ry*(sc**(p['beta_li']-1) if scale_cost else 1),ry) for ry in rep1)
    l2_repl=0.0; rep2=[]
    if has and kind=='li': rep2=repl_sched(life2); l2_repl=sum(d(E2*1e3*p['li_e_usd_kwh']*(1-p['li_cost_decline'])**ry,ry) for ry in rep2)
    # --- annual ---
    grid_MWh=res['grid_GWh']*1e3                      # aux already inside the balance (grid_GWh includes it when aux_h was passed)
    grid_cost=grid_MWh*p['price_usd_mwh']; carbon=grid_MWh*p['grid_co2']*p['carbon_usd_t']
    li_opex=(li_capex+(l2_capex if kind=='li' else 0))*p['li_opex_frac']; rf_opex=(E2*1e3*p['rf_opex_usd_kwh_yr'] if kind=='rfb' else 0.0)
    pv_opex=pv_capex*0.01; pump_cost=0.0   # pump energy is inside grid_MWh via balance
    uns_cost=res['EENS']*p['voll_usd_mwh'] if voll else 0.0
    annual=grid_cost+carbon+li_opex+rf_opex+pv_opex+uns_cost
    npv=li_capex+l2_capex+hvac_capex+pv_capex+annual*A+li_repl+l2_repl
    resid=0.0
    if kind=='rfb': npv+=d(rf_stack*0.8,p['rf_stack_life']); resid=rf_elec*p['rf_elec_residual']; npv-=d(resid,T)
    # --- VRFB-layer LCOS breakdown ---
    lcos=None
    if kind=='rfb':
        D_=res['D2']*A
        parts=dict(capex=l2_capex, opex=rf_opex*A, pump=res['pump_GWh']*1e3*p['price_usd_mwh']*A, chiller=chill_MWh*p['price_usd_mwh']*A,
                   stack_repl=d(rf_stack*0.8,p['rf_stack_life']), residual=-d(resid,T))
        nc=sum(parts.values()); parts_M={k:v/1e6 for k,v in parts.items()}
        lcos=dict(D_rf_MWh_yr=res['D2'],C_rf_MWh_yr=res['C2'],D_disc=D_,parts_M=parts_M,lcos_nc=nc/D_,
                  lcos_ci_hi=(nc+res['C2']*A*p['price_usd_mwh'])/D_, lcos_ci_lo=nc/D_)
    # --- carbon (operational + embodied) ---
    emb=(LiE*1e3*69*(1+len(rep1)) + (E2*1e3*69*(1+len(rep2)) if kind=='li' else 0) + (E2*1e3*60 if kind=='rfb' else 0))/1e6   # kt (Note 10 factors)
    co2_op=grid_MWh*p['grid_co2']*T/1e3
    return dict(npv_M=npv/1e6, li_life=life1, l2_life=life2, n_repl=len(rep1), n_repl2=len(rep2), hvac_MWh=hvac_MWh, chill_MWh=chill_MWh,
                hvac_kwth=hvac_kwth, hvac_capex_M=hvac_capex/1e6, m_cal=mc1, m_cyc=my1, m_cal2=mc2, Tcell=th1['Tmean'], Tcell_max=th1['Tmax'],
                co2_kt=co2_op+emb, co2_op_kt=co2_op, co2_emb_kt=emb, lcos=lcos, aux_h=aux_h, li_capex_M=li_capex/1e6, l2_capex_M=l2_capex/1e6,
                li_repl_M=li_repl/1e6, l2_repl_M=l2_repl/1e6, grid_MWh=grid_MWh, capex_M=(li_capex+l2_capex+hvac_capex+pv_capex)/1e6,
                parts_M=dict(li_capex=li_capex/1e6,l2_capex=l2_capex/1e6,hvac_capex=hvac_capex/1e6,pv_capex=pv_capex/1e6,
                             grid=(grid_cost+carbon)*A/1e6,opex=(li_opex+rf_opex+pv_opex)*A/1e6,li_repl=li_repl/1e6,l2_repl=l2_repl/1e6,
                             uns=uns_cost*A/1e6,rf_stack_repl=(d(rf_stack*0.8,p['rf_stack_life'])/1e6 if kind=='rfb' else 0),resid=-(d(resid,T)/1e6 if kind=='rfb' else 0)))

def run_coupled(P_nom,cfg,load,pv,cap,p,agg,T_amb_h,policy='precharge',grid_max=None,lead_h=6.0,T_set=25.0,q_max=None,soh=1.0,
                alloc='split',events=None,ws=None,n_iter=2,rf_mult=1.0):
    """dispatch -> thermal/aux -> dispatch with aux in the balance (fixed-point, n_iter passes)."""
    aux=None; hist=[]
    for it in range(n_iter):
        res=simulate(P_nom,cfg,load,pv,cap,p,policy=policy,grid_max=grid_max,lead_h=lead_h,aux_h=aux,soh=soh,alloc=alloc,events=events,ws=ws)
        e=econ(P_nom,cfg,res,p,agg,T_amb_h,T_set=T_set,q_max=q_max,rf_mult=rf_mult)
        hist.append(dict(EENS=res['EENS'],npv=e['npv_M'],aux_GWh=res['aux_GWh']))
        aux=e['aux_h']
    return res,e,hist
