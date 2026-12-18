import numpy as np, pandas as pd, json, glob, os
from scipy import signal
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in ['NotoSansCJK-Regular.ttc','NotoSansCJK-Bold.ttc']: fm.fontManager.addfont('/usr/share/fonts/opentype/noto/'+f)
plt.rcParams['font.family']=fm.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(); plt.rcParams['axes.unicode_minus']=False
NAVY,TEAL,AMBER,GREEN,RED,GRAY='#12324A','#1C7293','#D98324','#3E7C59','#B5443B','#7A7A7A'
FS=50.0; DT=1/FS; rng=np.random.default_rng(7)

# ---- load 10 sessions as per-unit traces (mean = 1) ----
traces=[]
for f in sorted(glob.glob('aidc_data/*.csv')):
    df=pd.read_csv(f, usecols=lambda c: c=='timestamp' or (c.startswith('gpu') and c.endswith('_power_W')))
    gp=[c for c in df.columns if c.endswith('_power_W')]
    t=pd.to_datetime(df['timestamp']); ts=(t-t.iloc[0]).dt.total_seconds().values
    P=df[gp].sum(axis=1).values; tg=np.arange(0,ts[-1],DT); Pg=np.interp(tg,ts,P)
    traces.append(Pg/Pg.mean())
L=min(len(x) for x in traces); traces=[x[:L] for x in traces]
b_lo,a_lo=signal.butter(3,(1/60)/(FS/2),'low')

def aggregate(K):
    idx=rng.integers(0,len(traces),K); off=rng.integers(0,L,K)
    agg=np.zeros(L)
    for i,o in zip(idx,off): agg+=np.roll(traces[i],o)
    return agg/K

def metrics(x):
    m=x.mean(); lo=signal.filtfilt(b_lo,a_lo,x-m); fast=(x-m)-lo
    pp=(x.max()-x.min())/m*100
    r1=np.abs(np.diff(x[::int(FS)])).max()/m*100
    r1p=np.percentile(np.abs(np.diff(x[::int(FS)])),99)/m*100
    e=np.cumsum(fast)*DT/3600; E_buf=(e.max()-e.min())/m*1e3        # Wh per kW mean
    thr=np.sum(np.abs(fast))*DT/3600/2/m                             # kWh per kW-mean per 15 min (half of |x| integral = throughput one-way)
    thr_day=thr*96                                                   # per day
    return dict(pp=pp,ramp1s=r1,ramp1s_p99=r1p,E_buf_Wh_kW=E_buf,thr_kWh_kW_day=thr_day, std=x.std()/m*100)

Ks=[1,2,4,8,16,32,64,128,256,512]
OUT={}
for K in Ks:
    ms=[metrics(aggregate(K)) for _ in range(12)]
    OUT[K]={k:float(np.median([m[k] for m in ms])) for k in ms[0]}
    print(K, {k:round(v,2) for k,v in OUT[K].items()})
json.dump(OUT,open('agg_results.json','w'),indent=1)

# ---- figure ----
fig,axs=plt.subplots(1,3,figsize=(13,4.3)); fig.subplots_adjust(left=0.06,right=0.98,top=0.85,bottom=0.30,wspace=0.3)
ax=axs[0]; ax.plot(Ks,[OUT[k]['pp'] for k in Ks],'o-',color=RED,label='첨두-첨두 스윙'); ax.plot(Ks,[OUT[k]['ramp1s'] for k in Ks],'s-',color=AMBER,label='1초 최대 램프')
ax.plot(Ks,[OUT[k]['ramp1s_p99'] for k in Ks],'^--',color=AMBER,alpha=0.6,label='1초 램프 p99')
ax.set_xscale('log',base=2); ax.set_ylabel('평균 부하 대비 (%)'); ax.set_xlabel('동시 독립 잡 수 K'); ax.legend(fontsize=8.5,frameon=False)
ax.set_title('출력 계층 요구 vs 잡 동기화',fontsize=11,fontweight='bold',color=NAVY)
ax=axs[1]; ax.plot(Ks,[OUT[k]['E_buf_Wh_kW'] for k in Ks],'o-',color=TEAL); ax.set_xscale('log',base=2); ax.set_yscale('log')
ax.set_ylabel('버퍼 에너지 (Wh per kW 평균부하)'); ax.set_xlabel('동시 독립 잡 수 K'); ax.set_title('1분 미만 대역 버퍼 에너지',fontsize=11,fontweight='bold',color=NAVY)
ax2=ax.twinx(); ax2.plot(Ks,[OUT[k]['E_buf_Wh_kW']*1e5/1e3 for k in Ks],alpha=0); ax2.set_ylabel('100 MW 환산 (kWh)',color=GRAY); ax2.set_yscale('log')
ax=axs[2]; ax.plot(Ks,[OUT[k]['thr_kWh_kW_day'] for k in Ks],'o-',color=NAVY); ax.set_xscale('log',base=2)
ax.set_ylabel('미세사이클 처리량 (kWh per kW·일)'); ax.set_xlabel('동시 독립 잡 수 K'); ax.set_title('출력 계층이 매일 처리하는 미세사이클',fontsize=11,fontweight='bold',color=NAVY)
for a in axs:
    for s in ['top','right']: a.spines[s].set_visible(False)
    a.grid(alpha=0.25,ls=':')
k1=OUT[1]; k64=OUT[64]; k512=OUT[512]
fig.text(0.5,0.04,f'실측 노드 트레이스 10개를 K개 잡(무작위 위상)으로 집계. 단일 동기화 잡(K=1)에서는 스윙 {k1["pp"]:.0f}%·1초 램프 {k1["ramp1s"]:.0f}%이나, K=64에서 {k64["pp"]:.0f}%·{k64["ramp1s"]:.0f}%, K=512에서 {k512["pp"]:.0f}%·{k512["ramp1s"]:.0f}%로 감쇠(≈1/√K).\n'
         f'버퍼 에너지는 K=1에서 {k1["E_buf_Wh_kW"]:.2f} Wh/kW(100 MW: {k1["E_buf_Wh_kW"]*100:.0f} kWh) → K=64에서 {k64["E_buf_Wh_kW"]:.3f} Wh/kW. 출력 계층 sizing은 사이트의 잡 동기화 정도가 결정한다 — 실측 데이터 요청의 핵심 항목.',
         ha='center',fontsize=9.2,color='#333333',linespacing=1.6)
plt.savefig('figT_aggregation.png',dpi=170,facecolor='white'); plt.close()

# ---- export a 1-min texture and fast-throughput for Tier A (K=64 typical, K=1 worst) ----
for K,tag in [(64,'multi'),(1,'sync')]:
    a=aggregate(K); n=int(60*FS); m1=a[:len(a)//n*n].reshape(-1,n).mean(axis=1)   # 1-min means, p.u.
    np.save(f'texture_{tag}.npy', m1)
print('done')
