"""
Regional weather for the AIDC-HESS model.
Tier 1: measured TMY (EPW) files -> pvlib PVWatts fixed-tilt PV per kWp + hourly ambient temperature.
Tier 2: synthetic TMY from monthly climatology (T_mean, diurnal range, clearness), same PV pipeline,
        generator validated against the seven measured files.
Outputs per region: hourly PV per kWp (8760), hourly T (8760), annual CF, temperature-integrated
Li-ion aging multipliers and VRFB chiller fraction.
"""
import numpy as np, pandas as pd, pvlib, json, glob
W='/home/claude/work/'
def pv_from_weather(df, lat, lon, tz=0):
    """df: hourly with ghi, dni, dhi, temp_air, wind_speed (index tz-aware). Returns AC per kWp (PVWatts, fixed tilt=lat*0.76, south)."""
    loc=pvlib.location.Location(lat,lon,tz=tz)
    sp=loc.get_solarposition(df.index)
    tilt=abs(lat)*0.76; az=180 if lat>=0 else 0
    poa=pvlib.irradiance.get_total_irradiance(tilt,az,sp['apparent_zenith'],sp['azimuth'],df['dni'],df['ghi'],df['dhi'],model='haydavies',dni_extra=pvlib.irradiance.get_extra_radiation(df.index))
    tcell=pvlib.temperature.pvsyst_cell(poa['poa_global'],df['temp_air'],df.get('wind_speed',1.0))
    pdc=pvlib.pvsystem.pvwatts_dc(poa['poa_global'],tcell,1000.0,-0.0035)   # per kWp
    pac=pvlib.inverter.pvwatts(pdc,1000.0/0.96)*0.86/0.96                     # ~14% system losses (PVWatts default) then inverter
    return np.clip(np.nan_to_num(pac.values)/1000.0,0,1)                       # kW per kWp
def load_epw(path):
    df,meta=pvlib.iotools.read_epw(path)
    df.index=pd.date_range('2019-01-01',periods=len(df),freq='h',tz=int(meta['TZ']*60) if False else 'UTC')  # treat local time as UTC-offset-free
    lat,lon=meta['latitude'],meta['longitude']
    # solar position needs local time: shift index by timezone
    tz=meta['TZ']; df.index=pd.date_range('2019-01-01',periods=len(df),freq='h',tz=pvlib.location.Location(lat,lon).tz)
    df.index=df.index.tz_localize(None).tz_localize(f'Etc/GMT{-int(tz):+d}')
    return df,lat,lon
def synth_tmy(lat, lon, Tm_month, Trange_month, kt_month, seed=0):
    """Synthetic hourly year from monthly climatology: clear-sky (Ineichen) x clearness with day-to-day AR(1) + intra-day noise; temperature = monthly mean + diurnal cosine + AR noise."""
    r=np.random.default_rng(seed)
    idx=pd.date_range('2019-01-01',periods=8760,freq='h',tz='UTC')
    loc=pvlib.location.Location(lat,lon,tz='UTC')
    cs=loc.get_clearsky(idx,model='ineichen')
    m=idx.month.values-1; doy=idx.dayofyear.values; h=idx.hour.values+lon/15.0  # local solar hour approx
    # daily clearness AR(1) around monthly kt
    kd=np.zeros(365); kd[0]=kt_month[0]
    for d in range(1,365):
        mm=idx[d*24].month-1; kd[d]=kt_month[mm]+0.55*(kd[d-1]-kt_month[idx[(d-1)*24].month-1])+r.normal(0,0.13)
    kd=np.clip(kd,0.15,0.95); kh=np.repeat(kd,24)[:8760]
    intra=np.zeros(8760); e=r.normal(0,1,8760); phi=np.exp(-1/3.0)
    for k in range(1,8760): intra[k]=phi*intra[k-1]+e[k]
    kappa=np.clip(kh+0.08*intra/intra.std(),0.05,1.0)
    ghi=cs['ghi'].values*kappa
    # split ghi into dni/dhi with Erbs
    sp=loc.get_solarposition(idx); erbs=pvlib.irradiance.erbs(ghi,sp['zenith'].values,idx)
    T=Tm_month[m]+0.5*Trange_month[m]*np.cos(2*np.pi*(h-15)/24)
    tn=np.zeros(8760); e2=r.normal(0,1,8760); phi2=np.exp(-1/36.0)
    for k in range(1,8760): tn[k]=phi2*tn[k-1]+e2[k]
    T=T+2.0*tn/tn.std()
    df=pd.DataFrame({'ghi':ghi,'dni':erbs['dni'],'dhi':erbs['dhi'],'temp_air':T,'wind_speed':2.0},index=idx)
    return df
def temp_factors(T):
    """Hourly-integrated multipliers: Li calendar aging (x2 per 10 C above 15, capped), Li cycle aging (mild), VRFB chiller fraction of discharged energy."""
    cal=np.clip(2**((T-15)/10),0.7,3.0).mean(); cyc=np.clip(1+0.03*(T-15),0.8,1.8).mean()
    chill=(np.clip((T-15)/15,0,1)*(1-0.78)/3.5).mean()
    hot_hours=(T>=30).mean()
    return dict(cal=float(cal),cyc=float(cyc),chill=float(chill),Tmean=float(T.mean()),Tmax=float(np.percentile(T,99)),hot_frac=float(hot_hours))
# ---------------- regions ----------------
# Monthly climatology (WMO-normal level): T_mean (C), diurnal range (C), monthly clearness index k_t (calibrated to Global Solar Atlas PVOUT)
REGIONS={
 'Texas (ERCOT)':      dict(lat=31.0,lon=-99.0,Tm=[9,11,15,19,24,27,29,29,25,20,14,10],Tr=[13,13,13,13,12,12,13,13,13,13,13,12],kt=[.52,.55,.58,.6,.6,.62,.65,.65,.6,.58,.53,.5]),
 'Alberta':            dict(lat=53.0,lon=-114.0,Tm=[-10,-8,-3,4,10,14,17,16,11,4,-4,-9],Tr=[10,10,10,12,13,13,14,14,13,12,10,10],kt=[.5,.52,.55,.55,.55,.55,.58,.58,.55,.52,.48,.48]),
 'Quebec':             dict(lat=46.0,lon=-73.0,Tm=[-10,-8,-2,6,13,18,21,20,15,8,1,-7],Tr=[9,9,9,10,11,11,11,11,11,9,8,8],kt=[.45,.5,.5,.5,.5,.52,.52,.52,.5,.45,.4,.4]),
 'Korea (Suwon)':      dict(lat=37.3,lon=127.0,Tm=[-2,0,5,12,17,22,25,26,21,14,7,0],Tr=[9,10,11,12,12,10,8,8,10,12,10,9],kt=[.5,.5,.5,.52,.52,.45,.4,.45,.5,.55,.5,.5]),
 'China (Ulanqab)':    dict(lat=41.0,lon=113.0,Tm=[-13,-9,-2,6,13,18,20,18,12,4,-5,-11],Tr=[12,13,14,15,15,14,13,13,14,14,13,12],kt=[.6,.62,.62,.62,.6,.58,.55,.57,.62,.62,.6,.6]),
 'China (Guangdong)':  dict(lat=23.0,lon=113.0,Tm=[14,15,18,23,26,28,29,29,28,25,20,16],Tr=[8,8,7,7,7,7,8,8,8,9,9,9],kt=[.4,.35,.35,.38,.42,.45,.52,.52,.5,.52,.5,.45]),
 'Saudi (NEOM)':       dict(lat=28.0,lon=35.0,Tm=[16,17,20,24,28,31,33,33,31,27,22,18],Tr=[11,11,12,13,13,13,13,13,13,12,11,11],kt=[.65,.66,.66,.66,.7,.72,.72,.72,.7,.68,.65,.63]),
 'UAE (Abu Dhabi)':    dict(lat=24.4,lon=54.5,Tm=[19,20,23,27,31,33,35,35,33,29,25,21],Tr=[11,11,11,12,12,12,12,12,12,12,11,11],kt=[.62,.62,.6,.62,.66,.66,.62,.62,.65,.66,.65,.62]),
 'India (Hyderabad)':  dict(lat=17.4,lon=78.5,Tm=[22,25,28,31,32,28,26,25,26,25,23,21],Tr=[14,14,14,13,12,9,7,7,8,10,13,14],kt=[.65,.66,.65,.62,.6,.45,.35,.35,.45,.55,.62,.65]),
 'Singapore':          dict(lat=1.3,lon=103.8,Tm=[27,27,28,28,28,28,28,28,28,28,27,27],Tr=[7,8,8,8,8,8,8,8,8,8,7,7],kt=[.45,.5,.5,.48,.48,.48,.48,.48,.47,.46,.4,.4]),
 'Germany (Frankfurt)':dict(lat=50.1,lon=8.7,Tm=[1,2,6,10,14,17,19,19,15,10,5,2],Tr=[6,7,9,11,12,12,12,12,11,8,6,5],kt=[.3,.38,.42,.48,.5,.5,.5,.5,.48,.4,.3,.28]),
 'Spain (Aragon)':     dict(lat=41.6,lon=-0.9,Tm=[6,8,11,14,18,23,26,25,21,16,10,7],Tr=[9,10,12,12,13,14,14,14,13,11,9,8],kt=[.5,.55,.58,.58,.6,.65,.68,.66,.62,.55,.5,.48]),
 'Sweden (Uppsala)':   dict(lat=59.9,lon=17.6,Tm=[-3,-3,0,5,11,15,18,17,12,7,2,-1],Tr=[5,6,8,10,11,11,11,11,9,6,4,4],kt=[.3,.38,.45,.5,.52,.52,.5,.48,.45,.35,.28,.25]),
 'Australia (NSW)':    dict(lat=-33.9,lon=151.2,Tm=[23,23,21,18,15,13,12,13,15,18,20,22],Tr=[8,8,8,9,9,9,9,10,10,9,8,8],kt=[.55,.52,.52,.52,.5,.48,.52,.58,.58,.55,.52,.52]),
 'Chile (Atacama)':    dict(lat=-23.0,lon=-69.0,Tm=[21,21,20,18,16,14,13,14,15,17,18,20],Tr=[12,12,13,13,13,13,13,13,13,13,12,12],kt=[.75,.75,.75,.75,.72,.7,.72,.74,.75,.76,.76,.75]),
 'Brazil (Sao Paulo)': dict(lat=-23.5,lon=-46.6,Tm=[23,23,22,21,18,17,17,18,19,20,21,22],Tr=[9,9,9,9,9,9,9,10,9,9,9,9],kt=[.42,.45,.45,.48,.5,.5,.52,.55,.48,.45,.45,.42]),
}
MEASURED={'Virginia (PJM)':('tmy/USA_VA_Sterling-Washington.Dulles.Intl.AP.724030_TMY3.epw','mandate','humid',340,80),
          'Japan (Tokyo)':('tmy/tokyo.epw','none','humid',480,150)}
VALIDATION=[('Sterling VA','tmy/USA_VA_Sterling-Washington.Dulles.Intl.AP.724030_TMY3.epw'),('Chicago IL','tmy/USA_IL_Chicago-OHare.Intl.AP.725300_TMY3.epw'),('Golden CO','tmy/USA_CO_Golden-NREL.724666_TMY3.epw'),('Tampa FL','tmy/USA_FL_Tampa.Intl.AP.722110_TMY3.epw'),('San Francisco CA','tmy/USA_CA_San.Francisco.Intl.AP.724940_TMY3.epw'),('Tokyo JP','tmy/tokyo.epw')]
if __name__=='__main__':
    out={}
    # ---- Tier 1: measured ----
    for name,(path,reg,hum,ci,price) in MEASURED.items():
        df,lat,lon=load_epw(W+path); pv=pv_from_weather(df,lat,lon); T=df['temp_air'].values
        tf=temp_factors(T); out[name]=dict(tier='measured TMY',lat=lat,lon=lon,cf=float(pv.mean()),**tf,reg=reg,hum=hum,ci=ci,price=price)
        np.save(W+f'wx_{name}.npy',np.vstack([pv,T])); print(f'{name:22s} measured  CF {pv.mean():.3f}  Tmean {tf["Tmean"]:.1f}  cal {tf["cal"]:.2f}  chill {tf["chill"]*100:.1f}%')
    # ---- generator validation on measured files: fit monthly climatology from each EPW, resynthesize, compare CF & T ----
    val=[]
    for lab,path in VALIDATION:
        df,lat,lon=load_epw(W+path); pv_m=pv_from_weather(df,lat,lon); T=df['temp_air'].values; m=df.index.month.values-1
        Tm=[T[m==k].mean() for k in range(12)]; Tr=[np.mean([T[(m==k)][d*24:(d+1)*24].max()-T[(m==k)][d*24:(d+1)*24].min() for d in range(len(T[m==k])//24)]) for k in range(12)]
        loc=pvlib.location.Location(lat,lon,tz=df.index.tz); cs=loc.get_clearsky(df.index,model='ineichen')['ghi'].values
        kt=[np.nansum(df['ghi'].values[m==k])/max(np.nansum(cs[m==k]),1) for k in range(12)]
        dfs=synth_tmy(lat,lon,np.array(Tm),np.array(Tr),np.array(kt),seed=1); pv_s=pv_from_weather(dfs,lat,lon)
        tfm=temp_factors(T); tfs=temp_factors(dfs['temp_air'].values)
        val.append(dict(site=lab,cf_meas=float(pv_m.mean()),cf_syn=float(pv_s.mean()),Tmean_meas=tfm['Tmean'],Tmean_syn=tfs['Tmean'],cal_meas=tfm['cal'],cal_syn=tfs['cal'],chill_meas=tfm['chill'],chill_syn=tfs['chill']))
        print(f'VAL {lab:16s} CF meas {pv_m.mean():.3f} syn {pv_s.mean():.3f} ({(pv_s.mean()/pv_m.mean()-1)*100:+.1f}%) | cal {tfm["cal"]:.2f}/{tfs["cal"]:.2f} | chill {tfm["chill"]*100:.1f}/{tfs["chill"]*100:.1f}%')
    # ---- Tier 2: synthetic for remaining regions ----
    META={'Texas (ERCOT)':('mandate','mid',400,65),'Alberta':('mandate','dry',450,80),'Quebec':('allocation','humid',30,50),'Korea (Suwon)':('gate','humid',430,110),'China (Ulanqab)':('green80','dry',700,55),'China (Guangdong)':('green80','humid',450,80),'Saudi (NEOM)':('none','dry',570,50),'UAE (Abu Dhabi)':('none','humid',400,75),'India (Hyderabad)':('none','mixed',670,90),'Singapore':('cap','humid',497,180),'Germany (Frankfurt)':('eu','humid',330,190),'Spain (Aragon)':('eu','dry',150,100),'Sweden (Uppsala)':('none','cold',30,60),'Australia (NSW)':('none','mixed',525,100),'Chile (Atacama)':('none','dry',280,90),'Brazil (Sao Paulo)':('none','humid',103,100)}
    GSA_CF={'Texas (ERCOT)':0.18,'Alberta':0.15,'Quebec':0.14,'Korea (Suwon)':0.15,'China (Ulanqab)':0.18,'China (Guangdong)':0.13,'Saudi (NEOM)':0.22,'UAE (Abu Dhabi)':0.21,'India (Hyderabad)':0.19,'Singapore':0.14,'Germany (Frankfurt)':0.115,'Spain (Aragon)':0.19,'Sweden (Uppsala)':0.11,'Australia (NSW)':0.18,'Chile (Atacama)':0.26,'Brazil (Sao Paulo)':0.16}
    for name,c in REGIONS.items():
        shape=np.array(c['kt'])/np.mean(c['kt']); reg,hum,ci,price=META[name]; target=GSA_CF[name]
        lo,hi=0.3,1.05
        for _ in range(9):   # bisection on clear-sky ratio level so annual CF matches Global Solar Atlas PVOUT
            lev=(lo+hi)/2; kap=np.clip(lev*shape,0.15,0.98)
            dfs=synth_tmy(c['lat'],c['lon'],np.array(c['Tm']),np.array(c['Tr']),kap,seed=7); pv=pv_from_weather(dfs,c['lat'],c['lon'])
            if pv.mean()<target: lo=lev
            else: hi=lev
        T=dfs['temp_air'].values; tf=temp_factors(T)
        out[name]=dict(tier='synthetic TMY (climatology shape, level calibrated to Global Solar Atlas)',lat=c['lat'],lon=c['lon'],cf=float(pv.mean()),cf_target=target,kappa_level=float(lev),**tf,reg=reg,hum=hum,ci=ci,price=price)
        np.save(W+f'wx_{name}.npy',np.vstack([pv,T])); print(f'{name:22s} synthetic CF {pv.mean():.3f}  Tmean {tf["Tmean"]:.1f}  cal {tf["cal"]:.2f}  chill {tf["chill"]*100:.1f}%')
    json.dump(dict(regions=out,validation=val),open(W+'weather_regions.json','w'),indent=1)
    print('done')
