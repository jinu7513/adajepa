from base4 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#233848','font.size':10,'axes.titleweight':'bold'})
pal={'C6':'#56a6ae','C7':'#005878','S6':'#ecb355','S7':'#bf4217','shared':'#202832','source':'#202832','C3':'#9b518b'}
def finish(title,name):
 fig.suptitle(title,fontsize=14,fontweight='bold')
 for a in axes:a.grid(axis='y',alpha=.19)
 fig.tight_layout(pad=1.45)
 tmp=Path(name+'.tmp.png');fig.savefig(tmp,dpi=170);tmp.replace(name+'.png')
for name,keys,title in [('matched',['F','app','state'],'H6   •   TRAIN palette, seed 0     |     SG pending'),('gradient',['G_over_total','G_cos','selectivity'],'H2   •   Local contrasts at saved weights, seed 0')]:
 fig,axes=plt.subplots(1,3,figsize=(12,4))
 for ax,k in zip(axes,keys):
  used=set()
  for r in rows('matched_curves.csv' if name=='matched' else 'gradient_paths.csv'):
   m=r['model'].replace('pilot','')
   if m not in pal or not r.get(k):continue
   x=[0,11,61929,185787,309645].index(int(r['step']))
   ax.scatter(x+.055*(list(pal).index(m)-1.5),float(r[k]),s=55,color=pal[m],label=m if m not in used else None)
   used.add(m)
  ax.set_xticks(range(5),['0','11*','E1','E3','E5']);ax.set_xlabel('Completed updates   (* CPU pilot)')
  ax.set_title(dict(F='Appearance fraction',app='Appearance energy',state='State energy',G_over_total='Scaled G / total gradient',G_cos='Cosine with appearance gradient',selectivity='Adam relative selectivity')[k])
  if k not in ['G_cos','state']:ax.set_yscale('log')
 axes[1].legend(fontsize=8,ncol=2,loc='best')
 finish(title,name)
fig,axes=plt.subplots(1,3,figsize=(12,4))
for ax,m in zip(axes,['C7','S7','D7']):
 for i,(t,c) in enumerate([('block','#005878'),('agent','#bf4217')]):
  for j,(col,ag) in enumerate([('default','agent'),('default','alt'),('violet','agent'),('violet','alt')]):
   r=next(r for r in rows('object_probes.csv') if (r['model'],r['target'],r['color'],r['agent'],r['latent'],r['stratum'])==(m,t,col,ag,'observed','all'))
   y=float(r['rmse']);ax.errorbar(j+.14*i,y,yerr=[[y-float(r['lo'])],[float(r['hi'])-y]],fmt='o',capsize=4,color=c,label=t if j==0 else None)
 ax.set_xticks(range(4),['D / blue','D / alt','V / blue','V / alt']);ax.set_title(m);ax.set_ylabel('Position RMSE (world px)');ax.legend(fontsize=8)
finish('H4/B2   •   Agent paint and visual readouts     |     Seed 0, paired 95% intervals','objects')
fig,axes=plt.subplots(1,3,figsize=(12,4))
for i,m in enumerate(['C3','C7']):
 for j,col in enumerate(['default','red']):
  a=[r for r in rows('cost_components.csv') if (r['model'],r['color'],r['kind'],r['H'])==(m,col,'predicted','1')]
  for h,k in enumerate(['sdV','sdP']):
   axes[h].scatter(np.arange(15)+1,[float(r[k]) for r in a],color=pal[m],marker=['o','x'][j],alpha=.8,label=m+' '+col)
   axes[h].set_yscale('log');axes[h].set_title(['Visual SD','Proprio SD'][h]);axes[h].set_xlabel('Physical start')
  b=[float(r['dblock']) for r in rows('cost_interventions.csv') if (r['model'],r['color'],r['variant'],r['H'])==(m,col,'scale','1')]
  x=i*2+j
  axes[2].scatter(x+np.linspace(-.16,.16,15),b,color=pal[m],alpha=.55)
  axes[2].scatter(x,np.mean(b),marker='_',s=240,color='black')
axes[0].legend(fontsize=8,ncol=2);axes[2].axhline(0,color='grey',lw=.6);axes[2].set_xticks(range(4),['C3 D','C3 R','C7 D','C7 R']);axes[2].set_title('Change in block regret');axes[2].set_xlabel('Lower is better   •   bars show means')
finish('C1/C2   •   One-step fixed candidates     |     Seed 0, 15 starts','cost')
