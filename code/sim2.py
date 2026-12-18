import numpy as np, json, time, sys, os
W=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,W)
from sim import make_pv, PARAMS as P0
rng=np.random.default_rng(42)
DT_H=1/60.0; N=365*24*60
AGG=json.load(open(os.path.join(W,'agg_results.json')))

# ---------------- load with real texture ----------------
def make_load(P_nom, K_tag='multi', seed=1):
    r=np.random.default_rng(seed)
    tex=np.load(os.path.join(W,f'texture_{K_tag}.npy'))       # 1-min means, p.u.
    reps=N//len(tex)+2; tiled=np.concatenate([np.roll(tex,r.integers(0,len(tex))) for _ in range(reps)])[:N]
    t_h=np.arange(N)*DT_H; day=t_h/24
    base=0.72; diurnal=0.06*np.sin(2*np.pi*(day-0.25)); weekly=-0.04*(((t_h//24)%7)>=5)
    regime=np.zeros(N); i=0; st=0
    while i<N:
        d=int(r.exponential(6*60)); regime[i:i+d]=r.uniform(0.04,0.09)*(1 if st else -1); i+=d; st^=1
    L=P_nom*(base+diurnal+weekly+regime)*tiled
    return np.clip(L,0.30*P_nom,1.05*P_nom)

# ---------------- risk windows & events ----------------
def risk_mask():
    t_h=np.arange(N)*DT_H; hod=t_h%24; doy=(t_h/24)%365
    summer=(doy>=151)&(doy<273); winter=(doy<59)|(doy>=334)
    return (summer&(hod>=14)&(hod<21))|(winter&(hod>=17)&(hod<21))
RISK=risk_mask()
WIN_SOON=np.zeros(N,bool)
for k in range(N): WIN_SOON[k]=RISK[k:k+360].any() and not RISK[k]
def make_events(n, seed):
    r=np.random.default_rng(seed); cap=np.ones(N); idx=np.nonzero(RISK)[0]; ev=[]
    for _ in range(n):
        s=int(r.choice(idx)); d=int(r.uniform(2,6)*60); cap[s:s+d]=0.30; ev.append((s,d))
    return cap,ev

# ---------------- dispatch ----------------
def simulate(P_nom,cfg,load,pv,cap,p,reserve_MWh,reserve_mode,standby_mode):
    LiP,LiE=cfg['Li']; RfP,RfE=cfg['RFB'] if cfg['RFB'] else (0.0,0.0); has=RfP>0
    ec_li=ed_li=p['eta_li']**0.5; ec_rf=ed_rf=p['eta_rfb']**0.5
    soc_li=0.5*LiE; soc_rf=0.5*RfE; tau=p['tau_split_min']; a=np.exp(-1/tau); slow=0.0
    grid=np.zeros(N); uns=0.0; li_thru=0.0; rf_thru=0.0; pump=0.0; curt=0.0; soc_li_tr=np.zeros(N)
    for k in range(N):
        net=pv[k]-load[k]
        inwin=RISK[k]; floor=(reserve_MWh if (reserve_mode=='static' or inwin or (reserve_mode=='precharge' and WIN_SOON[k])) else 0.0)
        precharge=(reserve_mode=='precharge' and WIN_SOON[k] and cap[k]>=1.0 and has and soc_rf<reserve_MWh)
        if cap[k]<1.0: floor=0.0
        if has:
            sp=slow; slow=a*slow+(1-a)*net; su=slow+tau*(slow-sp)
            want=su+(soc_li-0.5*LiE)/LiE*0.8*LiP
            if want>0:
                p_rf=min(want,RfP,(RfE-soc_rf)/(DT_H*ec_rf)); soc_rf+=p_rf*ec_rf*DT_H
            else:
                p_rf=-min(-want,RfP,max(soc_rf-floor,0.0)*ed_rf/DT_H); soc_rf+=p_rf/ed_rf*DT_H
            rf_thru+=abs(p_rf)*DT_H
            active=abs(p_rf)>0.02*RfP
            hot = active or (pv[k]>0.05*P_nom) if standby_mode=='naive' else (active or inwin)
            pump+=(p['pump_frac']*abs(p_rf)+(p['standby_frac']*RfP if hot else 0.0))*DT_H
            res=net-p_rf
        else:
            p_rf=0.0; res=net
        if res>0:
            p_li=min(res,LiP,(LiE-soc_li)/(DT_H*ec_li)); soc_li+=p_li*ec_li*DT_H; curt+=(res-p_li)*DT_H; g=0.0
        else:
            need=-res; fl=(0.0 if (cap[k]<1.0 or has) else floor)
            p_li=-min(need,LiP,max(soc_li-fl,0.0)*ed_li/DT_H); soc_li+=p_li/ed_li*DT_H
            na=need+p_li; gmax=cap[k]*load[k]
            if na<=gmax: g=na
            else:
                g=gmax; short=na-gmax
                if has:
                    extra=min(short,max(RfP-abs(p_rf),0.0),soc_rf*ed_rf/DT_H)
                    if extra>0: soc_rf-=extra/ed_rf*DT_H; rf_thru+=extra*DT_H; short-=extra
                uns+=short*DT_H
        if precharge:
            pc=min(max(RfP-abs(p_rf),0.0),(reserve_MWh-soc_rf)/(DT_H*ec_rf)); soc_rf+=pc*ec_rf*DT_H; g+=pc; rf_thru+=pc*DT_H; pump+=p['pump_frac']*pc*DT_H
        li_thru+=abs(p_li)*DT_H; grid[k]=g; soc_li_tr[k]=soc_li
    dod=float(np.clip(2*np.sqrt(2)*soc_li_tr.std()/LiE,0.05,1.0))
    return dict(load_GWh=load.sum()*DT_H/1e3, grid_GWh=grid.sum()*DT_H/1e3, self_suff=1-grid.sum()/load.sum(),
                li_EFC=li_thru/(2*LiE), rf_EFC=(rf_thru/(2*RfE) if has else 0.0), li_thru_GWh=li_thru/1e3, rf_thru_GWh=rf_thru/1e3,
                pump_GWh=pump/1e3, unserved_MWh=uns, curt_GWh=curt/1e3, li_dod=dod, load_mean=float(load.mean()))

# ---------------- economics with RFB-layer LCOS ----------------
def econ(P_nom,cfg,res,p,scen,agg):
    LiP,LiE=cfg['Li']; RfP,RfE=cfg['RFB'] if cfg['RFB'] else (0.0,0.0); r=p['disc']; T=p['years']; sc=P_nom/100
    li_capex=(LiE*1e3*p['li_e_usd_kwh']+LiP*1e3*p['li_p_usd_kw'])*sc**(p['beta_li']-1)
    rf_stack=RfP*1e3*p['rf_stack_usd_kw']*sc**(p['beta_rf_stack']-1); rf_elec=RfE*1e3*p['rf_elec_usd_kwh']; rf_tank=RfE*1e3*p['rf_tank_usd_kwh']*sc**(p['beta_rf_tank']-1)
    rf_capex=rf_stack+rf_elec+rf_tank
    pv_capex=p['pv_mwp_per_mw']*P_nom*1e3*p['pv_usd_kw']*sc**(p['beta_pv']-1)
    # ---- Li degradation: slow cycles (1-min sim) + fast micro-cycles (Tier B) ----
    efc_slow=res['li_EFC']; f_slow=(res['li_dod']/0.8)**p['woehler_exp']
    thr_fast=agg['thr_kWh_kW_day']*res['load_mean']*1e3*365/1e3      # MWh/yr of fast throughput absorbed by Li
    efc_fast=thr_fast/(2*LiE); dod_fast=np.clip(agg['E_buf_Wh_kW']*res['load_mean']*1e3/1e3/LiE,0.005,1.0)
    f_fast=(dod_fast/0.8)**p['woehler_exp']
    cyc=0.2*(efc_slow*f_slow+efc_fast*f_fast)/p['li_cycle_life']*scen.get('cyc_mult',1.0)
    fade=cyc+p['li_cal_fade']*scen.get('cal_mult',1.0); life=0.2/fade
    repl=[]; t=life
    while t<T: repl.append(t); t+=life
    chill=scen.get('rf_chill',0.0)*res['rf_thru_GWh']/2*1e3   # MWh/yr of chiller electricity for VRFB thermal management
    grid_cost=(res['grid_GWh']*1e3+chill)*p['price_usd_mwh']; carbon=(res['grid_GWh']*1e3+chill)*p['grid_co2']*scen.get('carbon_usd_t',p['carbon_usd_t'])
    li_opex=li_capex*p['li_opex_frac']+(LiE*1e3*p['li_hvac_usd_kwh_yr'] if scen.get('hot') else 0)
    rf_opex=RfE*1e3*p['rf_opex_usd_kwh_yr']; pv_opex=pv_capex*0.01; pump_cost=res['pump_GWh']*1e3*p['price_usd_mwh']; uns_cost=res['unserved_MWh']*p['voll_usd_mwh']
    annual=grid_cost+carbon+li_opex+rf_opex+pv_opex+pump_cost+uns_cost
    disc=lambda v,y: v/(1+r)**y
    npv=li_capex+rf_capex+pv_capex+sum(disc(annual,y) for y in range(1,T+1))
    npv+=sum(disc(LiE*1e3*p['li_e_usd_kwh']*(1-p['li_cost_decline'])**ry*sc**(p['beta_li']-1),ry) for ry in repl)
    if RfP>0 and p['rf_stack_life']<T: npv+=disc(rf_stack*0.8,p['rf_stack_life'])
    resid=rf_elec*p['rf_elec_residual']; npv-=disc(resid,T)
    # RFB-layer LCOS at achieved utilisation
    if RfP>0:
        rf_cost=rf_capex+sum(disc(rf_opex+pump_cost,y) for y in range(1,T+1))+disc(rf_stack*0.8,p['rf_stack_life'])-disc(resid,T)
        rf_disch=sum(disc(res['rf_thru_GWh']/2*1e3,y) for y in range(1,T+1))
        rf_lcos=rf_cost/rf_disch
    else: rf_lcos=float('nan')
    return dict(npv_M=npv/1e6, li_life=life, n_repl=len(repl), rf_lcos=rf_lcos, efc_slow=efc_slow, efc_fast=efc_fast, dod_fast=float(dod_fast),
                rf_capex_M=rf_capex/1e6, li_capex_M=li_capex/1e6, rf_EFC=res['rf_EFC'], pump_cost_M=pump_cost/1e6, uns_cost_M=uns_cost/1e6)

def breakeven(P_nom,cfg_h,res_h,cfg_b,res_b,p,scen,agg):
    """find RFB cost multiplier m s.t. NPV_HESS = NPV_BESS; return m, implied capex $/kWh@10h and RFB LCOS"""
    eb=econ(P_nom,cfg_b,res_b,p,scen,agg)['npv_M']
    lo,hi=0.2,2.0
    for _ in range(40):
        m=(lo+hi)/2; q=dict(p); q['rf_stack_usd_kw']*=m; q['rf_elec_usd_kwh']*=m; q['rf_tank_usd_kwh']*=m
        e=econ(P_nom,cfg_h,res_h,q,scen,agg)
        if e['npv_M']>eb: hi=m
        else: lo=m
    q=dict(p); q['rf_stack_usd_kw']*=m; q['rf_elec_usd_kwh']*=m; q['rf_tank_usd_kwh']*=m
    e=econ(P_nom,cfg_h,res_h,q,scen,agg)
    capex10h=(q['rf_stack_usd_kw']/10+q['rf_elec_usd_kwh']+q['rf_tank_usd_kwh'])
    return dict(mult=m, capex_10h=capex10h, rf_lcos=e['rf_lcos'])

PARAMS=dict(P0); PARAMS.update(dict(eta_rfb=0.78))
SCEN={'temperate':dict(n_ev=0),'curtail':dict(n_ev=8),'hot':dict(n_ev=8,hot=True,cal_mult=1.8,cyc_mult=1.4)}
def configs(P):
    return {'BESS-8h':dict(Li=(1.0*P,8.0*P),RFB=None),
            'HESS-0.7P':dict(Li=(1.0*P,2.0*P),RFB=(0.7*P,6.0*P)),
            'HESS-1.0P':dict(Li=(1.0*P,2.0*P),RFB=(1.0*P,6.0*P)),
            'HESS-1.4P':dict(Li=(1.0*P,2.0*P),RFB=(1.4*P,6.0*P))}

if __name__=='__main__':
    t0=time.time(); OUT={}
    runs=[(100,'multi'),(500,'multi'),(100,'sync')]
    OLD=json.load(open('/home/claude/work/sim2_results.json'))
    for P,K in runs:
        agg=AGG['64' if K=='multi' else '1']
        load=make_load(P,K,seed=100+P); pv=make_pv(3.0*P,seed=200+P)
        for sn,scen in SCEN.items():
            cap,ev=make_events(scen['n_ev'],seed=300+P)
            reserve=3.0*P if scen['n_ev']>0 else 0.0
            key=f'{P}_{K}_{sn}'; OUT[key]={}
            cfg=configs(P)
            # BESS reference (static reserve)
            rb=simulate(P,cfg['BESS-8h'],load,pv,cap,PARAMS,reserve,'static','naive'); eb=econ(P,cfg['BESS-8h'],rb,PARAMS,scen,agg)
            OUT[key]['BESS-8h|static|naive']=dict(res={k:float(v) for k,v in rb.items()},eco=eb)
            print(f'{key:22s} BESS-8h            SS={rb["self_suff"]*100:5.1f} LiEFC {eb["efc_slow"]:4.0f}+{eb["efc_fast"]:4.0f}fast life {eb["li_life"]:4.1f} NPV {eb["npv_M"]:7.1f}',flush=True)
            for cn in ['HESS-0.7P','HESS-1.0P','HESS-1.4P']:
                for rm in (['static','dynamic','precharge'] if scen['n_ev']>0 else ['static']):
                    for sm in ['naive','smart']:
                        kk=f'{cn}|{rm}|{sm}'
                        if rm!='precharge' and kk in OLD.get(key,{}):
                            OUT[key][kk]=OLD[key][kk]; continue
                        rh=simulate(P,cfg[cn],load,pv,cap,PARAMS,reserve,rm,sm); eh=econ(P,cfg[cn],rh,PARAMS,scen,agg)
                        be=breakeven(P,cfg[cn],rh,cfg['BESS-8h'],rb,PARAMS,scen,agg)
                        OUT[key][f'{cn}|{rm}|{sm}']=dict(res={k:float(v) for k,v in rh.items()},eco=eh,be=be)
                        print(f'{key:22s} {cn} {rm:7s} {sm:5s} SS={rh["self_suff"]*100:5.1f} LiEFC {eh["efc_slow"]:4.0f}+{eh["efc_fast"]:4.0f} life {eh["li_life"]:4.1f} '
                              f'rfEFC {rh["rf_EFC"]:4.0f} rfLCOS {eh["rf_lcos"]:5.0f} pump {rh["pump_GWh"]:4.1f} uns {rh["unserved_MWh"]:5.0f} NPV {eh["npv_M"]:7.1f} ({(eh["npv_M"]/eb["npv_M"]-1)*100:+5.1f}%)  BE: ${be["capex_10h"]:4.0f}/kWh LCOS {be["rf_lcos"]:4.0f}',flush=True)
    json.dump(OUT,open('/home/claude/work/sim2_results.json','w'),indent=1,default=float)
    print('elapsed',time.time()-t0)
