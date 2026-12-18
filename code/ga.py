import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Ellipse
import figstyle; figstyle.apply(12); plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':110})
NAVY,TEAL,AMBER,RED,GRAY,LIGHT='#12324A','#1C7293','#D98324','#B5443B','#6b6b6b','#eef2f6'
A3=json.load(open('g3_analysis.json')); mp=A3['map']['Sterling VA (measured TMY)']
fig=plt.figure(figsize=(13.28,5.31),dpi=100); fig.patch.set_facecolor('white')
# banner
fig.text(0.02,0.945,'Reserve preservation is a control capability, not a chemistry property',fontsize=19.5,fontweight='bold',color=NAVY,va='center')
fig.text(0.02,0.885,'Li-ion vs Li-ion/VRFB storage for AI data centers under instructed grid curtailment — architecture-neutral co-design, 100 MW, 8 events yr⁻¹, held-out validation',fontsize=11.2,color=GRAY,va='center')
# ---- panel 1: architectures + cost
ax=fig.add_axes([0.03,0.10,0.31,0.64]); ax.set_xlim(0,10); ax.set_ylim(-1.6,10); ax.axis('off')
fig.text(0.03,0.80,'1  Same firm service, equal reserve & refill freedom',fontsize=12.3,fontweight='bold',color=NAVY)
def block(x,y,w,h,c,txt='',fs=7):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.15',fc=c,ec='none')); 
    if txt: ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,color='white',fontweight='bold')
rows=[('Li-ion only  7 h, reserve f = 0.6',820,[(NAVY,2.6,'Li-ion')]),
      ('Li-ion / Li-ion partition  2 + 6 h',855,[(NAVY,0.8,'Li'),(AMBER,1.8,'Li reserve')]),
      ('Li-ion / VRFB hybrid  2 + 6 h, 0.7P',910,[(NAVY,0.8,'Li'),(TEAL,1.8,'VRFB')])]
for i,(name,npc,blocks) in enumerate(rows):
    y=8.0-i*2.9; x=0.2
    for c,w,t in blocks: block(x,y,w,1.0,c,t); x+=w+0.08
    ax.text(0.2,y+1.25,name,fontsize=9.9,color='#222')
    bl=npc/1000*4.6; ax.add_patch(Rectangle((3.6,y+0.15),bl,0.7,fc=[NAVY,AMBER,TEAL][i],alpha=0.9))
    ax.text(3.6+bl+0.12,y+0.5,f'{npc} M$'+('' if i==0 else f' (+{(npc-820)/820*100:.0f} %)'),va='center',fontsize=10.7,fontweight='bold',color='#222')
    ax.text(3.6,y-0.35,'✔ zero unserved energy, all base-case realizations',fontsize=8.6,color='#2CA02C')
ax.plot([3.6,3.6+4.6],[-0.05,-0.05],color=GRAY,lw=0.8); [ax.plot([3.6+t/1000*4.6]*2,[-0.05,-0.25],color=GRAY,lw=0.8) for t in (0,500,1000)]; [ax.text(3.6+t/1000*4.6,-0.55,str(t),ha='center',va='top',fontsize=8.6,color=GRAY) for t in (0,500,1000)]
ax.text(3.6+2.3,-1.15,'20-yr net present cost (M$, from zero)',ha='center',va='top',fontsize=9.1,color=GRAY)
# ---- panel 2: notice
ax=fig.add_axes([0.41,0.12,0.22,0.62]); ax.set_xlim(-0.6,2.6); ax.set_ylim(0,600); 
for s in ['top','right']: ax.spines[s].set_visible(False)
fig.text(0.37,0.80,'2  Notice time dominates reliability',fontsize=12.3,fontweight='bold',color=NAVY)
fig.text(0.37,0.765,'(Li-ion 7 h shown; all architectures 156–248 / 493–505)',fontsize=9.3,color=GRAY)
v=[0,156,493]; cols=['#2CA02C',AMBER,RED]
ax.bar([0,1,2],v,color=cols,width=0.62)
for i,x in enumerate(v): ax.text(i,x+12,('0' if x==0 else f'{x}'),ha='center',fontsize=11.7,fontweight='bold')
ax.set_xticks([0,1,2]); ax.set_xticklabels(['6 h notice\n+ pre-charge','2 h notice','no notice'],fontsize=10.4); ax.set_ylabel('Unserved energy (MWh yr⁻¹)',fontsize=10.4); ax.tick_params(labelsize=9.8)
ax.text(1.0,330,'static floor (always protected):\n0 MWh at +4–8 % cost',ha='center',fontsize=9.4,color=NAVY,bbox=dict(fc=LIGHT,ec='none',pad=3))
# ---- panel 3: lever map
ax=fig.add_axes([0.70,0.12,0.215,0.62])
RF=[m for m in mp['RF'] if m!=0.75]; keep=[i for i,m in enumerate(mp['RF']) if m!=0.75]; Z=np.array(mp['dNPV'])[:,keep]; AG=mp['AG']
im=ax.imshow(Z,cmap='RdBu',vmin=-150,vmax=150,aspect='auto',origin='lower',extent=[RF[0]-0.05,RF[-1]+0.05,-0.5,len(AG)-0.5])
for i,a in enumerate(AG):
    for j,m in enumerate(RF): ax.text(m,i,f'{Z[i,j]:+.0f}',ha='center',va='center',fontsize=8.2,color=('white' if abs(Z[i,j])>90 else 'black'))
ax.set_yticks(range(len(AG))); ax.set_yticklabels([f'×{a}' for a in AG],fontsize=9.8); ax.set_xticks(RF); ax.set_xticklabels([str(m) for m in RF],fontsize=9.8)
ax.set_xlabel('VRFB capital multiplier',fontsize=10.4); ax.set_ylabel('Li-ion aging multiplier',fontsize=10.4)
fig.text(0.665,0.80,'3  When does the flow battery win?',fontsize=12.3,fontweight='bold',color=NAVY)
fig.text(0.665,0.765,'ΔNPC hybrid − Li-ion (M$): blue Li-ion cheaper, red hybrid cheaper',fontsize=9.8,color=GRAY)
# break-even boxes
fig.text(0.925,0.70,'Break-even\n(any one):',fontsize=10.4,fontweight='bold',color=NAVY,va='top')
fig.text(0.925,0.59,'VRFB capex\n×0.43',fontsize=10.4,va='top')
fig.text(0.925,0.48,'Li-ion cost\n≥ 240 $/kWh',fontsize=10.4,va='top')
fig.text(0.925,0.37,'Li-ion aging\n×2.1',fontsize=10.4,va='top')
fig.text(0.925,0.26,'Climate:\n±0.2 % only',fontsize=10.4,va='top',color=GRAY)
fig.text(0.5,0.015,'S. J. Kwon · Reliability-constrained co-design of lithium-ion and vanadium-flow energy storage systems for grid-constrained AI data centers',ha='center',fontsize=9.8,color=GRAY)
plt.savefig('Graphical_abstract.png',dpi=300,facecolor='white'); plt.savefig('submission/hires/Graphical_abstract.pdf',facecolor='white'); plt.savefig('submission/hires/Graphical_abstract_600dpi.png',dpi=600,facecolor='white'); plt.savefig('Graphical_abstract_preview.png',dpi=100,facecolor='white'); print('ok')
