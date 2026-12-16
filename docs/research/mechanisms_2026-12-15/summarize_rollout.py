from local15 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
starts=read(B/'fresh_open_loop_5step_20261206/bank_manifest.json')['starts']
assert [x['id'] for x in starts]==list(range(15)) and len({x['source']['episode'] for x in starts})==15
index=lambda r:(r['model'],int(r['seed']),r['mode'],int(r['H']),r['color'])
a=rows('rollout_starts.csv');d={(*index(r),int(r['start'])):r for r in a}
b=rows('rollout.csv');ref={index(r):r for r in b}
assert len(a)==len(d)==2700 and len(b)==len(ref)==180
w=np.vstack([np.ones(15)/15,weights(range(15))])
models=['D7','S7','C7']
stats=[];values={};seedrows=[]
def add(key,x):
 p=x.mean(0);lo,hi=ci(p[1:])
 stats.append(dict(model=key[0],mode=key[1],H=key[2],color=key[3],metric=key[4],mean=p[0],sd=x[:,0].std(ddof=1),lo=lo,hi=hi,**{f'seed{i}':t for i,t in enumerate(x[:,0])}))
for m,mode,h,c in itertools.product(models,['AR','TF'],range(1,6),['default','redBlock']):
 def get(k):
  return np.array([[float(d[m,i,mode,h,c,j][k]) for j in range(15)] for i in range(3)])@w.T
 data=dict(Q=get('err')/get('copy'),NSE=get('response')/get('action'),regret=get('regret'),cos=get('dot')/np.sqrt(get('power')*get('action')))
 if c=='redBlock':data['tracking']=get('E')/get('A')
 for k,x in data.items():
  np.testing.assert_allclose(x[:,0],[float(ref[m,i,mode,h,c][k]) for i in range(3)])
  key=m,mode,h,c,k;values[key]=x;add(key,x)
 if c=='redBlock':
  radius=np.array([float(next(r['radius2'] for r in rows('cross_seeds.csv') if r['model']==m and int(r['seed'])==i and r['basis']=='full')) for i in range(3)])[:,None]
  for k in ['A','E']:
   key=m,mode,h,c,k+'_norm';x=get(k)/radius;values[key]=x;add(key,x)
for (m,mode,h,c,k),x in values.items():
 if h==1:np.testing.assert_allclose(x,values[m,'TF',h,c,k])
 if mode=='AR':
  if k not in ['Q','A_norm']:add((m,'AR-TF',h,c,k),x-values[m,'TF',h,c,k])
  if m!='S7':add((m+'-S7',mode,h,c,k),x-values['S7',mode,h,c,k])
write('rollout_summary.csv',stats)
fig,ax=plt.subplots(1,3,figsize=(11,3.7),layout='constrained')
for p,k,title in zip(ax,['tracking','NSE','regret'],['Offset tracking NSE','Red response NSE','Red goal regret']):
 for m,col in zip(models,['#b24c28','#225da4','#11816e']):
  rr=[r for r in stats if r['model']==m and r['mode']=='AR' and r['color']=='redBlock' and r['metric']==k]
  u,v,l,t=np.array([[r[a] for r in rr] for a in ['H','mean','lo','hi']])
  p.plot(u,v,'o-',label=m,color=col);p.fill_between(u,l,t,alpha=.12,color=col)
 p.set(title=title,xticks=range(1,6),xlabel='Forecast step');p.grid(alpha=.2)
 if k!='regret':p.axhline(1,color='gray',linestyle=':')
ax[0].legend();fig.suptitle('Autoregressive forecasts   /   3 training seeds   /   95% paired start bootstrap')
fig.savefig('rollout.png',dpi=165)
