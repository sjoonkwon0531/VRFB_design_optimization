"""
AIDC HESS (Li-ion + VRFB) vs BESS-only simulation.
1-minute resolution, 1 year, extrapolated to 20-year economics.
All assumptions are explicit in PARAMS and documented in the report.
"""
import numpy as np, json, time
rng = np.random.default_rng(42)

DT_H = 1/60.0                  # hours per step
N = 365*24*60                  # steps per year

# ----------------------------------------------------------------------
# 1. LOAD MODEL  L(t) = P_nom * [ b + diurnal + weekly + regime + noise ]
# ----------------------------------------------------------------------
def make_load(P_nom, seed=1):
    r = np.random.default_rng(seed)
    t_h = np.arange(N) * DT_H
    day = t_h / 24.0
    base = 0.72
    diurnal = 0.06 * np.sin(2*np.pi*(day - 0.25))            # inference traffic peak ~ afternoon
    weekly  = -0.04 * (((t_h // 24) % 7) >= 5)              # weekend dip
    # training/inference regime switching (Markov, dwell ~ exp mean 6 h)
    regime = np.zeros(N)
    i = 0; state = 0
    while i < N:
        dwell = int(r.exponential(6*60))
        amp = r.uniform(0.04, 0.09) * (1 if state else -1)
        regime[i:i+dwell] = amp
        i += dwell; state ^= 1
    # sub-hour fluctuation: AR(1) with tau ~ 8 min (gives 1min-1h band mass)
    tau = 8.0
    phi = np.exp(-1/tau)
    ar = np.zeros(N); e = r.normal(0, 1, N)
    for k in range(1, N):
        ar[k] = phi*ar[k-1] + e[k]
    ar *= 0.085 / ar.std()
    # sub-minute burst noise (white, ~18% band share target)
    fast = r.normal(0, 0.040, N)
    # rare large steps (checkpoint/restart), 40-70% pk-pk, lasting 10-90 s -> at 1-min resolution appears as single-step spikes
    spikes = np.zeros(N)
    n_sp = int(N * 0.0007)
    idx = r.integers(0, N, n_sp)
    spikes[idx] = r.uniform(-0.25, 0.25, n_sp)
    L = P_nom * (base + diurnal + weekly + regime + ar + fast + spikes)
    return np.clip(L, 0.35*P_nom, 1.0*P_nom)

def band_share(x):
    x = x - x.mean()
    F = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), d=60.0)   # Hz
    psd = np.abs(F)**2
    tot = psd[1:].sum()
    f_hr = 1/3600.0; f_10m = 1/600.0
    s_mid  = psd[(f >= f_hr)].sum()/tot          # 1 min .. 1 h  (resolved up to Nyquist = 2 min)
    s_sub10 = psd[(f >= f_10m)].sum()/tot        # < 10 min
    s_slow = psd[(f > 0) & (f < f_hr)].sum()/tot
    return dict(mid=float(s_mid), sub10min=float(s_sub10), slow=float(s_slow))

# ----------------------------------------------------------------------
# 2. PV MODEL  (Korea 37.5N-like, CF ~ 16%)
# ----------------------------------------------------------------------
def make_pv(P_mwp, seed=7):
    r = np.random.default_rng(seed)
    t_h = np.arange(N) * DT_H
    doy = (t_h/24.0) % 365
    hod = t_h % 24
    decl = 23.45*np.sin(2*np.pi*(284+doy)/365)*np.pi/180
    lat = 37.5*np.pi/180
    ha = (hod - 12)*15*np.pi/180
    cosz = np.sin(lat)*np.sin(decl) + np.cos(lat)*np.cos(decl)*np.cos(ha)
    cs = np.clip(cosz, 0, None)**1.15                     # clear-sky shape
    # cloud process: daily clearness index AR(1) + intra-day variability
    ndays = 365
    kd = np.zeros(ndays); kd[0] = 0.55
    for d in range(1, ndays):
        kd[d] = 0.55 + 0.6*(kd[d-1]-0.55) + r.normal(0, 0.15)
    kd = np.clip(kd, 0.15, 0.95)
    k_min = np.repeat(kd, 24*60)[:N]
    intra = np.zeros(N); e = r.normal(0, 1, N); phi = np.exp(-1/20.0)
    for k in range(1, N):
        intra[k] = phi*intra[k-1] + e[k]
    intra = 0.12*intra/intra.std()
    kappa = np.clip(k_min + intra, 0.05, 1.0)
    pv = P_mwp * cs * kappa * 0.92                        # 0.92: inverter/soiling
    pv = np.clip(pv, 0, P_mwp)
    # normalise to CF ~16%
    cf = pv.mean()/P_mwp
    pv *= 0.16/cf
    return np.clip(pv, 0, P_mwp)

# ----------------------------------------------------------------------
# 3. CURTAILMENT EVENTS (grid-instructed load reduction)
# ----------------------------------------------------------------------
def make_events(n_events, seed=3):
    r = np.random.default_rng(seed)
    cap = np.ones(N)          # allowed grid import fraction (of load)
    ev = []
    for _ in range(n_events):
        start = r.integers(0, N - 8*60)
        dur = int(r.uniform(2, 6)*60)
        cap[start:start+dur] = 0.30
        ev.append((int(start), int(dur)))
    return cap, ev

# ----------------------------------------------------------------------
# 4. DISPATCH
# ----------------------------------------------------------------------
def simulate(P_nom, cfg, load, pv, cap, params, reserve_MWh=0.0):
    """cfg: dict with Li (P_MW, E_MWh), RFB (P_MW, E_MWh) (RFB may be None)
    reserve_MWh: energy floor held for grid-curtailment ride-through (in RFB if present, else Li)"""
    p = params
    LiP, LiE = cfg['Li']; RfP, RfE = cfg['RFB'] if cfg['RFB'] else (0.0, 0.0)
    has_rfb = RfP > 0
    eta_c_li = p['eta_li']**0.5; eta_d_li = p['eta_li']**0.5
    eta_c_rf = p['eta_rfb']**0.5; eta_d_rf = p['eta_rfb']**0.5
    soc_li = 0.5*LiE; soc_rf = 0.5*RfE
    tau = p['tau_split_min']; a = np.exp(-1/tau)
    slow = 0.0
    grid = np.zeros(N); unserved = np.zeros(N)
    li_thru = 0.0; rf_thru = 0.0; pump = 0.0; li_maxp = 0.0
    soc_li_tr = np.zeros(N); soc_rf_tr = np.zeros(N)
    li_pow = np.zeros(N); rf_pow = np.zeros(N)
    curt_pv = 0.0
    rf_hot = 0.0
    for k in range(N):
        net = pv[k] - load[k]            # + surplus / - deficit
        if has_rfb:
            slow_prev = slow
            slow = a*slow + (1-a)*net
            if p.get('lead_comp', True):
                slow_used = slow + tau*(slow - slow_prev)     # first-order lag compensation (proxy for forecast)
            else:
                slow_used = slow
            fast = net - slow_used
        else:
            slow = 0.0; fast = net
        # --- RFB handles slow component ---
        p_rf = 0.0
        if has_rfb:
            want = slow_used
            # SOC-bias: keep Li near mid-SOC by shifting bias to RFB
            bias = (soc_li - 0.5*LiE)/LiE * 0.8*LiP
            want += bias
            if want > 0:   # charge
                p_rf = min(want, RfP, (RfE - soc_rf)/(DT_H*eta_c_rf))
                soc_rf += p_rf*eta_c_rf*DT_H
            else:
                floor = 0.0 if cap[k] < 1.0 else reserve_MWh
                p_rf = -min(-want, RfP, max(soc_rf - floor, 0.0)*eta_d_rf/DT_H)
                soc_rf += p_rf/eta_d_rf*DT_H
            rf_thru += abs(p_rf)*DT_H
            # pump parasitic: proportional when running, standby when hot (daylight or deficit hours)
            hot = (abs(p_rf) > 0.02*RfP) or (pv[k] > 0.05*P_nom)
            pump += (p['pump_frac']*abs(p_rf) + (p['standby_frac']*RfP if hot else 0.0))*DT_H
            rf_hot += (1.0 if hot else 0.0)
            residual = net - p_rf
        else:
            residual = net
        # --- Li-ion handles remainder (fast + spill) ---
        if residual > 0:
            p_li = min(residual, LiP, (LiE - soc_li)/(DT_H*eta_c_li))
            soc_li += p_li*eta_c_li*DT_H
            left = residual - p_li
            curt_pv += left*DT_H                 # surplus curtailed (no export)
            g = 0.0
        else:
            need = -residual
            floor_li = 0.0 if (cap[k] < 1.0 or has_rfb) else reserve_MWh
            p_li = -min(need, LiP, max(soc_li - floor_li, 0.0)*eta_d_li/DT_H)
            soc_li += p_li/eta_d_li*DT_H
            need_after = need + p_li             # p_li negative
            # curtailment cap on grid import
            g_max = cap[k]*load[k]
            if need_after <= g_max:
                g = need_after
            else:
                g = g_max
                short = need_after - g_max
                # emergency: pull extra from RFB beyond slow allocation if available
                if has_rfb:
                    extra = min(short, RfP - abs(p_rf) if abs(p_rf) < RfP else 0.0, soc_rf*eta_d_rf/DT_H)
                    if extra > 0:
                        soc_rf -= extra/eta_d_rf*DT_H
                        rf_thru += extra*DT_H
                        p_rf -= extra
                        short -= extra
                unserved[k] = short
        li_thru += abs(p_li)*DT_H
        li_maxp = max(li_maxp, abs(p_li))
        grid[k] = g
        soc_li_tr[k] = soc_li; soc_rf_tr[k] = soc_rf
        li_pow[k] = p_li; rf_pow[k] = p_rf
    dod_eff = float(np.clip(2*np.sqrt(2)*soc_li_tr.std()/LiE, 0.05, 1.0)) if LiE > 0 else 0.0
    ramp = np.abs(np.diff(load))
    load_E = load.sum()*DT_H
    grid_E = grid.sum()*DT_H
    res = dict(
        load_GWh=load_E/1e3, grid_GWh=grid_E/1e3, pv_GWh=pv.sum()*DT_H/1e3,
        self_suff=1 - grid_E/load_E,
        li_EFC=li_thru/(2*LiE) if LiE > 0 else 0.0,
        li_thru_GWh=li_thru/1e3, rf_thru_GWh=rf_thru/1e3,
        pump_GWh=pump/1e3, unserved_MWh=unserved.sum()*DT_H,
        curt_pv_GWh=curt_pv/1e3, li_maxP=li_maxp,
        rf_hot_frac=rf_hot/N, li_dod_eff=dod_eff, li_soc_std=float(soc_li_tr.std()),
        ramp_max=float(ramp.max()), ramp_p99=float(np.percentile(ramp, 99)),
    )
    traces = dict(soc_li=soc_li_tr, soc_rf=soc_rf_tr, li_pow=li_pow, rf_pow=rf_pow, grid=grid)
    return res, traces

# ----------------------------------------------------------------------
# 5. ECONOMICS  (20-yr NPV of total cost; scale law on CAPEX)
# ----------------------------------------------------------------------
def economics(P_nom, cfg, res, params, scen):
    p = params
    LiP, LiE = cfg['Li']; RfP, RfE = cfg['RFB'] if cfg['RFB'] else (0.0, 0.0)
    r = p['disc']; T = p['years']
    sc = (P_nom/100.0)
    # --- CAPEX with scale law ---
    li_capex = (LiE*1e3*p['li_e_usd_kwh'] + LiP*1e3*p['li_p_usd_kw']) * sc**(p['beta_li']-1)
    rf_stack = RfP*1e3*p['rf_stack_usd_kw'] * sc**(p['beta_rf_stack']-1)
    rf_elec  = RfE*1e3*p['rf_elec_usd_kwh'] * sc**(p['beta_rf_elec']-1)
    rf_tank  = RfE*1e3*p['rf_tank_usd_kwh'] * sc**(p['beta_rf_tank']-1)
    rf_capex = rf_stack + rf_elec + rf_tank
    pv_capex = p['pv_mwp_per_mw']*P_nom*1e3*p['pv_usd_kw'] * sc**(p['beta_pv']-1)
    capex = li_capex + rf_capex + pv_capex
    # --- Li-ion degradation & replacement timing ---
    efc_yr = res['li_EFC']
    dod_factor = (res['li_dod_eff']/0.8)**p['woehler_exp']   # damage per EFC ~ DOD^(k-1), ref DOD 0.8
    cyc_fade_yr = 0.2*efc_yr/p['li_cycle_life']*dod_factor
    cal_yr = p['li_cal_fade'] * scen.get('cal_mult', 1.0)
    fade_yr = cyc_fade_yr*scen.get('cyc_mult', 1.0) + cal_yr
    life = 0.2/fade_yr if fade_yr > 0 else 99.0
    repl_years = []
    t = life
    while t < T:
        repl_years.append(t); t += life
    # --- annual flows ---
    grid_cost = res['grid_GWh']*1e3*p['price_usd_mwh']
    carbon = res['grid_GWh']*1e3*p['grid_co2']*scen.get('carbon_usd_t', p['carbon_usd_t'])
    li_opex = li_capex*p['li_opex_frac'] + (LiE*1e3*p['li_hvac_usd_kwh_yr'] if scen.get('hot', False) else 0)
    rf_opex = RfE*1e3*p['rf_opex_usd_kwh_yr']
    pv_opex = pv_capex*0.01
    pump_cost = res['pump_GWh']*1e3*p['price_usd_mwh']
    unserved_cost = res['unserved_MWh']*p['voll_usd_mwh']
    annual = grid_cost + carbon + li_opex + rf_opex + pv_opex + pump_cost + unserved_cost
    npv = capex
    for y in range(1, T+1):
        npv += annual/(1+r)**y
    for ry in repl_years:
        cost = LiE*1e3*p['li_e_usd_kwh']*(1-p['li_cost_decline'])**ry * sc**(p['beta_li']-1)
        npv += cost/(1+r)**ry
    # RFB stack replacement once at year 12
    if RfP > 0 and p['rf_stack_life'] < T:
        npv += rf_stack*0.8/(1+r)**p['rf_stack_life']
    # residual value: electrolyte
    resid = rf_elec*p['rf_elec_residual']
    npv -= resid/(1+r)**T
    disch = (res['li_thru_GWh']+res['rf_thru_GWh'])/2*1e3   # MWh discharged per year
    disch_disc = sum(disch/(1+r)**y for y in range(1, T+1))
    storage_npv = li_capex + rf_capex + sum((li_opex+rf_opex+pump_cost)/(1+r)**y for y in range(1,T+1)) \
                  + sum(LiE*1e3*p['li_e_usd_kwh']*(1-p['li_cost_decline'])**ry*sc**(p['beta_li']-1)/(1+r)**ry for ry in repl_years) \
                  + (rf_stack*0.8/(1+r)**p['rf_stack_life'] if RfP>0 else 0) - resid/(1+r)**T
    lcos = storage_npv/disch_disc if disch_disc > 0 else float('nan')
    return dict(capex_M=capex/1e6, li_capex_M=li_capex/1e6, rf_capex_M=rf_capex/1e6, pv_capex_M=pv_capex/1e6,
                annual_M=annual/1e6, grid_cost_M=grid_cost/1e6, carbon_M=carbon/1e6,
                unserved_cost_M=unserved_cost/1e6, pump_cost_M=pump_cost/1e6,
                li_life_yr=life, n_repl=len(repl_years), npv_M=npv/1e6, lcos_usd_mwh=lcos,
                co2_kt=res['grid_GWh']*1e3*p['grid_co2']/1e3)

# ----------------------------------------------------------------------
PARAMS = dict(
    eta_li=0.90, eta_rfb=0.78,               # round-trip incl. PCS; RFB incl. hydraulic losses (pumps separate)
    pump_frac=0.03, standby_frac=0.006,      # pump: 3% of stack power when running; 0.6% of rated in hot standby
    tau_split_min=30.0,                      # L1 complementary-filter time constant
    li_e_usd_kwh=150.0, li_p_usd_kw=80.0,    # Li-ion energy + PCS
    rf_stack_usd_kw=500.0, rf_elec_usd_kwh=170.0, rf_tank_usd_kwh=50.0,   # -> 270 $/kWh at 10 h (SE&A 272)
    pv_usd_kw=650.0, pv_mwp_per_mw=3.0,
    beta_li=0.97, beta_rf_stack=0.85, beta_rf_elec=1.0, beta_rf_tank=0.85, beta_pv=0.95,
    woehler_exp=0.5,
    li_cycle_life=4000.0, li_cal_fade=0.02, li_cost_decline=0.03,
    li_opex_frac=0.02, li_hvac_usd_kwh_yr=4.0,
    rf_opex_usd_kwh_yr=6.8, rf_stack_life=12, rf_elec_residual=0.60,
    price_usd_mwh=100.0, grid_co2=0.4594, carbon_usd_t=30.0,
    voll_usd_mwh=10000.0, disc=0.05, years=20,
)

def configs(P):
    return {
        'BESS-8h':   dict(Li=(1.0*P, 8.0*P), RFB=None),                   # reference
        'HESS-A':    dict(Li=(1.0*P, 2.0*P), RFB=(0.7*P, 6.0*P)),         # long-duration RFB (8.6 h), Li takes PV peak
        'HESS-B':    dict(Li=(1.0*P, 2.0*P), RFB=(1.4*P, 6.0*P)),         # high-power RFB (4.3 h), Li stays shallow
        'HESS-C':    dict(Li=(1.0*P, 1.0*P), RFB=(1.4*P, 7.0*P)),         # minimal Li
    }

if __name__ == '__main__':
    t0 = time.time()
    OUT = {}
    scales = [50, 100, 500, 1000]
    # load model is scale-normalised; generate once per scale for its own seed
    for P in scales:
        load = make_load(P, seed=100+P)
        pv = make_pv(3.0*P, seed=200+P)
        bs = band_share(load)
        OUT[P] = dict(band=bs, load_mean=float(load.mean()), load_std=float(load.std()),
                      pv_cf=float(pv.mean()/(3.0*P)), scen={})
        for scen_name, scen in [('base', dict(n_ev=0)), ('curtail8', dict(n_ev=8)), ('curtail8_hot', dict(n_ev=8, hot=True, cal_mult=1.8, cyc_mult=1.4))]:
            cap, ev = make_events(scen['n_ev'], seed=300+P)
            OUT[P]['scen'][scen_name] = {}
            cfgs = dict(configs(P)); cfgs['HESS-B-naive'] = cfgs['HESS-B']
            for cname, cfg in cfgs.items():
                reserve = 3.0*P if scen['n_ev'] > 0 else 0.0     # 6 h x 0.5 P ride-through reserve
                prm = dict(PARAMS); prm['lead_comp'] = (cname != 'HESS-B-naive')
                res, tr = simulate(P, cfg, load, pv, cap, prm, reserve_MWh=reserve)
                eco = economics(P, cfg, res, PARAMS, scen)
                OUT[P]['scen'][scen_name][cname] = dict(res=res, eco=eco)
                print(f'{P:5d} MW {scen_name:13s} {cname:12s} SS={res["self_suff"]*100:5.1f}%  EFC/yr={res["li_EFC"]:6.0f} DOD={res["li_dod_eff"]:.2f} '
                      f'LiLife={eco["li_life_yr"]:4.1f}y  NPV={eco["npv_M"]:8.1f}M  LCOS={eco["lcos_usd_mwh"]:6.1f}  '
                      f'unsrv={res["unserved_MWh"]:7.1f}MWh  pump={res["pump_GWh"]:5.2f}GWh', flush=True)
                if P == 100 and scen_name == 'curtail8':
                    np.savez(f'/home/claude/work/trace_{cname}.npz', load=load, pv=pv, cap=cap, **tr)
                    OUT[P]['events'] = ev
        print(f'   band shares: {bs}   mean={load.mean():.1f} std={load.std():.1f}  pvCF={pv.mean()/(3*P):.3f}', flush=True)
    json.dump(OUT, open('/home/claude/work/sim_results.json', 'w'), indent=1, default=float)
    print('elapsed', time.time()-t0)
