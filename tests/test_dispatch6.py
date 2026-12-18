"""Invariant tests for sim6 (v4). Run: python3 tests/test_dispatch6.py  -> prints PASS/FAIL per test and exits nonzero on failure."""
import numpy as np, sys, os
W=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,W); os.chdir(W)
from sim6 import *
P=100; agg=AGG['64']; Ta=np.load('weather/wx_Virginia (PJM).npy')[1]
load=make_load(P,'multi',seed=100+P); pv=make_pv(3.0*P,seed=200+P); cap,ev=make_events(8,seed=300+P); ws=win_soon(6.0)
aux=np.full(8760,0.8)   # constant 0.8 MW auxiliary for balance test
fails=0
def check(name,ok,detail=''):
    global fails; print(('PASS ' if ok else 'FAIL ')+name+('  '+detail if detail else '')); fails+= (0 if ok else 1)
for kind in ['rfb','li',None]:
    cfg=dict(Li=(P,2*P),L2=((0.7*P,6*P,kind) if kind else None),f1=0.5,f2=0.6) if kind else dict(Li=(P,9*P),f1=0.5)
    r=simulate(P,cfg,load,pv,cap,PARAMS,policy='precharge',grid_max=1.3*P,aux_h=aux,trace=True,events=ev,ws=ws)
    ec=PARAMS['eta_li']**0.5; e2=(PARAMS['eta_rfb'] if kind=='rfb' else PARAMS['eta_li'])**0.5
    # 1. energy balance: PV + grid + unserved = load + aux + curtail + (stored energy change incl. losses) + pump
    E_in=pv.sum()*DT_H+r['grid_tr'].sum()*DT_H+r['EENS']
    stored1=(r['soc1_tr'][-1]-0.5*cfg['Li'][1]); losses1=r['C1']*(1-ec)+r['D1']*(1/ec-1)
    stored2=(r['soc2_tr'][-1]-0.5*(cfg['L2'][1] if kind else 0)) if kind else 0.0; losses2=(r['C2']*(1-e2)+r['D2']*(1/e2-1)) if kind else 0.0
    E_out=load.sum()*DT_H+r['aux_GWh']*1e3+r['curt_GWh']*1e3+stored1+losses1+stored2+losses2+r['pump_GWh']*1e3
    check(f'energy balance ({kind})',abs(E_in-E_out)/E_out<1e-6,f'residual {(E_in-E_out)/E_out*100:.5f}%')
    # 2. SOC bounds
    ok=(r['soc1_tr']>=-1e-6).all() and (r['soc1_tr']<=cfg['Li'][1]+1e-6).all()
    if kind: ok&=(r['soc2_tr']>=-1e-6).all() and (r['soc2_tr']<=cfg['L2'][1]+1e-6).all()
    check(f'SOC bounds ({kind})',ok)
    # 3. unserved only inside events
    check(f'unserved only in events ({kind})',(r['uns_tr'][cap>=1.0]==0).all(),f'EENS {r["EENS"]:.3f}')
    # 4. import cap: outside events g<=1.3P; inside events g<=cap*load
    g=r['grid_tr']; ok=(g[cap>=1.0]<=1.3*P+1e-6).all() and (g[cap<1.0]<=cap[cap<1.0]*load[cap<1.0]+1e-6).all()
    check(f'import cap ({kind})',ok,f'max outside {g[cap>=1.0].max():.2f} MW')
    # 5. floors respected in protected periods outside events (no discharge below floor): SOC at end of any protected, non-event step >= floor - one step of charge tolerance
    prot=(RISK|ws)&(cap>=1.0)
    fl1=cfg['f1']*cfg['Li'][1]
    # a floor can be violated only if entered below it (refill in progress); test: SOC never DEcreases below floor while protected
    s1=r['soc1_tr']; dec=(np.diff(s1)<-1e-9); below=(s1[1:]<fl1-1e-6); viol=(dec&below&prot[1:]).sum()
    check(f'Li floor not drawn down when protected ({kind})',viol==0,f'violations {viol}')
    # 6. event logs sum to EENS
    check(f'event log consistency ({kind})',abs(sum(x['ENS_MWh'] for x in r['events'])-r['EENS'])<1e-6)
# 7. thermal: one-way heat coefficients
p_c=np.zeros(8760); p_d=np.zeros(8760); p_c[:]=10.0
th=li_thermal(p_c,p_d,900,np.full(8760,25.0),PARAMS,T_set=25.0)
eta_cell=PARAMS['eta_li']**0.5/PARAMS['eta_pcs']; check('thermal loss = (1-eta_cell)P_c',abs(th['loss_MWh']-(1-eta_cell)*10*8760)<1e-6,f'eta_cell={eta_cell:.4f}')
# 8. aging multipliers reference: 25 C, 50 % SOC -> 1
check('calendar multiplier reference =1',abs(cal_mult(np.full(8760,0.5),np.full(8760,25.0))-1)<1e-9)
print('ALL PASS' if fails==0 else f'{fails} FAILED'); sys.exit(fails)
