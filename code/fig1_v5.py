import json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import figstyle; figstyle.apply(12); plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110})
RED,CYAN,GREEN,NAVY='#D62728','#00A6D6','#2CA02C','#12324A'
W='/home/claude/work/'
RR=json.load(open(W+'aidc_real_results.json')); AG=json.load(open(W+'agg_results.json'))
ORDER=['IMG_B200_bs128','IMG_B200_bs512','IMG_B200_img128','IMG_B200_model512','IMG_H100_bs512','LLM_B200_8B_bs2','LLM_B200_1B_bs16','LLM_B200_8B_bs32','LLM_B200_8B_seq4096','LLM_H100_8B_bs32']
LAB={'IMG_B200_bs128':'Diff. B200 b128','IMG_B200_bs512':'Diff. B200 b512','IMG_B200_img128':'Diff. B200 img128','IMG_B200_model512':'Diff. B200 model512','IMG_H100_bs512':'Diff. H100 b512','LLM_B200_8B_bs2':'LLaMA-8B B200 b2','LLM_B200_1B_bs16':'LLaMA-1B B200 b16','LLM_B200_8B_bs32':'LLaMA-8B B200 b32','LLM_B200_8B_seq4096':'LLaMA-8B B200 s4096','LLM_H100_8B_bs32':'LLaMA-8B H100 b32'}
def sp(a):
    for s in ['top','right']: a.spines[s].set_visible(False)
    a.grid(alpha=0.25,ls=':'); a.set_axisbelow(True)
def lab(a,t): a.text(-0.14,1.04,t,transform=a.transAxes,fontsize=17.6,fontweight='bold',va='bottom',ha='left')
fig,axs=plt.subplots(2,3,figsize=(13.5,8.6),gridspec_kw=dict(width_ratios=[1.35,1,1])); fig.subplots_adjust(left=0.07,right=0.985,top=0.95,bottom=0.09,wspace=0.42,hspace=0.55)
X=np.arange(10); lo=np.array([RR[n]['share']['lo']*100 for n in ORDER]); mid=np.array([RR[n]['share']['mid']*100 for n in ORDER]); hi=np.array([RR[n]['share']['hi']*100 for n in ORDER])
# ---- a
ax=axs[0,0]; ax.bar(X,lo,color=GREEN,label='slow (>1 min)'); ax.bar(X,mid,bottom=lo,color=CYAN,label='mid (1 s–1 min)'); ax.bar(X,hi,bottom=lo+mid,color=RED,edgecolor=RED,linewidth=1.2,label='fast (<1 s), share printed above bar')
for i in range(10):
    if lo[i]>3: ax.text(i,lo[i]/2,f'{lo[i]:.0f}',ha='center',va='center',fontsize=10.1,color='white',fontweight='bold')
    ax.text(i,lo[i]+mid[i]/2,f'{mid[i]:.0f}',ha='center',va='center',fontsize=10.1,color='white',fontweight='bold')
    ax.text(i,101.5,f'{hi[i]:.2f}',ha='center',va='bottom',fontsize=8.8,color=RED)
ax.set_xticks(X); ax.set_xticklabels([LAB[n] for n in ORDER],fontsize=9.2,rotation=35,ha='right'); ax.set_ylabel('Variance share (%)'); ax.set_ylim(0,112)
ax.legend(fontsize=9.7,frameon=False,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=3,handlelength=1.2,columnspacing=0.8); sp(ax); lab(ax,'a')
# ---- b
ax=axs[0,1]; pp=[RR[n]['pp'] for n in ORDER]; r1=[RR[n]['ramp1s_max'] for n in ORDER]
ax.barh(X,pp,color='#BFD7EA',label='peak-to-peak swing'); ax.barh(X,r1,color=RED,height=0.45,label='max 1-s ramp'); ax.set_yticks(X); ax.set_yticklabels([LAB[n] for n in ORDER],fontsize=9.5); ax.invert_yaxis(); ax.set_xlabel('% of mean node power'); ax.set_xlim(0,235)
ax.legend(fontsize=10.1,frameon=False,loc='lower right'); sp(ax); lab(ax,'b')
# ---- c
ax=axs[0,2]; Ehi=[RR[n]['E_hi']/RR[n]['mean']*1e3 for n in ORDER]; Emid=[RR[n]['E_mid']/RR[n]['mean']*1e3 for n in ORDER]; Elo=[RR[n]['E_lo']/RR[n]['mean']*1e3 for n in ORDER]
h=0.3; ax.barh(X-h,Ehi,h,color=RED,label='fast'); ax.barh(X,Emid,h,color=CYAN,label='mid'); ax.barh(X+h,Elo,h,color=GREEN,label='slow')
ax.set_xscale('log'); ax.set_xlim(1e-3,3e2); ax.set_yticks(X); ax.set_yticklabels(['']*10); ax.invert_yaxis(); ax.set_xlabel('Buffer energy (Wh per kW mean load)')
hh,ll=ax.get_legend_handles_labels(); ax.legend(hh[::-1],ll[::-1],fontsize=10.1,frameon=False,loc='lower center',ncol=3,bbox_to_anchor=(0.5,1.0),handlelength=1.2,columnspacing=1.0); sp(ax); lab(ax,'c')
# ---- d
Ks=[1,2,4,8,16,32,64,128,256,512]
ax=axs[1,0]; ax.plot(Ks,[AG[str(k)]['pp'] for k in Ks],'o-',color=RED,label='peak-to-peak swing'); ax.plot(Ks,[AG[str(k)]['ramp1s'] for k in Ks],'s-',color=CYAN,label='max 1-s ramp'); ax.plot(Ks,[AG[str(k)]['ramp1s_p99'] for k in Ks],'^--',color=GREEN,label='1-s ramp, p99')
ax.set_xscale('log',base=2); ax.set_ylabel('% of mean load'); ax.set_xlabel('Number of aggregated jobs K'); ax.legend(fontsize=10.8,frameon=False); sp(ax); lab(ax,'d')
# ---- e
ax=axs[1,1]; ax.plot(Ks,[AG[str(k)]['E_buf_Wh_kW'] for k in Ks],'o-',color=CYAN); ax.set_xscale('log',base=2); ax.set_yscale('log'); ax.set_ylabel('Sub-minute buffer energy (Wh per kW)'); ax.set_xlabel('Number of aggregated jobs K'); sp(ax); lab(ax,'e')
# ---- f
ax=axs[1,2]; ax.plot(Ks,[AG[str(k)]['thr_kWh_kW_day'] for k in Ks],'o-',color=NAVY); ax.set_xscale('log',base=2); ax.set_ylabel('Micro-cycling throughput (kWh per kW per day)'); ax.set_xlabel('Number of aggregated jobs K'); sp(ax); lab(ax,'f')
plt.savefig(W+'submission/Figure1.png',dpi=300,facecolor='white'); plt.savefig(W+'submission/hires/Figure1.pdf',facecolor='white'); plt.savefig(W+'submission/hires/Figure1_600dpi.png',dpi=600,facecolor='white'); plt.savefig(W+'figures_v4/Fig1_measured_loads.png',dpi=250,facecolor='white'); print('ok')
