from pair15 import *
from interactions import pairs
import matplotlib.pyplot as plt
from eval15 import episodes
stats=rows('mechanism.csv');cl=rows('clusters.csv')
keys=['A','P','E','NSE','cos','Renergy_norm','RQ','RNSE','Rcos','RRMS','swap','delta','native','delta_regret','Dvariance','Rvariance','state_gap']
agg=[];reps={}
for mode,bank,m in sorted(set((r['mode'],r['bank'],r['model']) for r in stats)):
 rs=[r for r in stats if (r['mode'],r['bank'],r['model'])==(mode,bank,m)]
 d=dict(model=m,mode=mode,bank=bank,n=len(rs))
 for k in keys:
  if not rs[0].get(k):continue
  v=[float(x[k]) for x in rs];d[k]=np.mean(v);d[k+'_sd']=np.std(v,ddof=1) if len(v)>1 else 'NA'
 agg.append(d)
write('mechanism_means.csv',agg)
for r in stats:
 if r['mode']!='joint':continue
 bank=r['bank'];m=r['model'];s=r['seed']
 g=[b for b in cl if (b['bank'],b['model'],b['seed'],b['mode'])==(bank,m,s,'joint')]
 assert len(g)==15
 w=weights([int(b['episode']) for b in g])
 def boot(k):return np.r_[float(r[k]),w@np.array([float(x[k]) for x in g])]
 v=float(r['radius2'])
 for k,x in dict(A=boot('actual')/v,E=boot('error')/v,NSE=boot('error')/np.maximum(boot('actual'),1e-20),Q=boot('Rprediction')/boot('Rtransition'),energy=boot('Renergy')/v,response=boot('Rloss')/boot('Renergy')).items():reps[bank,k,m,int(s)]=x
inter=[]
for bank,y,ab,(l,h) in itertools.product(['temporal','H1'],['A','E','NSE','Q','energy','response'],['SD','CD','CS'],pairs+[(4,7)]):
 diff=(l,h)==(4,7);allseeds=[]
 for i in range(3):
  try:z=[reps[bank,y,a+str(b),i] for a in ab for b in ([4,5,6,7] if diff else [l,h])]
  except KeyError:continue
  if diff:z=[z[k+2]-z[k] for k in [0,1,4,5]]
  allseeds.append((i,np.array(z)))
 for sc in ['matched','0','1','2']:
  g=[v for i,v in allseeds if sc=='matched' or sc==str(i)]
  row=dict(bank=bank,Y=y,contrast=ab,pair='(5-7)-(4-6)' if diff else f'{l}-{h}',scope=sc,n=len(g),I='NA')
  if g:
   a,b,c,d=np.mean(g,0);x=b-a-d+c;lo,hi=ci(x[1:])
   row.update(Xlow=a[0],Xhigh=b[0],Blow=c[0],Bhigh=d[0],X_effect=b[0]-a[0],B_effect=d[0]-c[0],I=x[0],lo=lo,hi=hi,sd=np.std([b[0]-a[0]-d[0]+c[0] for a,b,c,d in g],ddof=1) if len(g)>1 else 'NA')
  inter.append(row)
write('latent_interactions.csv',inter)
pairslog=[];curve=[];ev=rows('outcomes.csv');wt=weights(episodes)
for m in list(levels)+['S4','S5','S6']:
 if not cp(m).exists():continue
 cs=counts(m);pairslog+=cs
 if m not in levels:continue
 d=dict(model=m,p=levels[m],observed=np.mean([r['realized'] for r in cs]))
 for r in stats:
  if r['model']==m and r['seed']=='0' and r['mode']=='joint':
   for k in ['A','E','NSE','RQ','Renergy_norm']:
    for suffix in ['','_lo','_hi']:d[r['bank']+'_'+k+suffix]=float(r[k+suffix])
 a=[np.array([100*int(r['success']) for r in ev if r['model']==m and r['color']==c and r['seed']=='0']) for c in ['default','redBlock']]
 for k,x in zip(['Default','Red','Gap'],a+[a[0]-a[1] if all(len(x)==50 for x in a) else []]):
  if len(x):d[k]=x.mean();d[k+'_lo'],d[k+'_hi']=ci(wt@x)
 curve.append(d)
write('sweep.csv',curve);write('pair_counts.csv',pairslog)
fig,axes=plt.subplots(3,4,figsize=(14,9),layout='constrained')
for ax,k in zip(axes.flat,['temporal_A','temporal_E','temporal_NSE','temporal_RQ','H1_A','H1_E','H1_NSE','H1_Renergy_norm','Default','Red','Gap']):
 for r in curve:
  if k in r:
   x=r['observed'];ax.plot([x,x],[r[k+'_lo'],r[k+'_hi']],color='#397278');ax.scatter(x,r[k],color='#973b23',zorder=3)
 ax.set_title(k);ax.set_xticks([0,.25,.5,.75,1]);ax.set_xlim(-.1,1.1)
axes.flat[-1].axis('off');axes.flat[-1].text(0,.5,'Seed 0 · conditional 95% CI\nGap = Default − Red (pp)\nNo interpolation')
fig.supxlabel('Realized history–target mismatch');fig.savefig('sweep.png',dpi=150);plt.close(fig)
