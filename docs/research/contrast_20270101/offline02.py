from core02 import *
from health31 import fit,flat,bankdata
base=W/'attenuation_0707'
prev=here02.parent/'attenuation_20261228_0707'
assert sha(base/'states.npy')==read(prev/'audit.json')['inputs']['states.npy']
train=sorted((B/'C7/contact_diagnostics/replays').glob('train_*.npz'))
episodes=[int(np.load(f)['episode']) for f in train]
val=[int(np.load(read(bank/f'start_{j:03}.json')['source'])['episode']) for j in range(15)]
assert len(set(episodes))==48 and len(set(val))==15 and not set(episodes)&set(val)
u=np.vstack([np.ones(15)/15,weights(val)])
bs=[bankdata(j) for j in range(15)]
hit=np.stack([b['contact'].any(-1) for b in bs])
truth=np.stack([b['end'] for b in bs]).astype(float)
def labels(s):return {'xy':s[...,2:4],'deg':np.stack([np.cos(s[...,4]),np.sin(s[...,4])],-1)}
tr=labels(np.load(base/'states.npy')[:192].astype(float).reshape(48,4,7)[:,1:])
te=labels(truth)
old={(r['model'],int(r['seed']),r['color']):r for r in rows(prev/'metrics_by_seed.csv')}
rims={(r['model'],int(r['seed']),r['color'],int(r['start'])):r for r in rows(jdir/'starts.csv')}
health={(r['model'],int(r['seed']),r['color'],r['trained'],r['group'],r['target'],r['source']):float(r['rmse']) for r in rows(here/'health.csv')}
raw=[];tab=[];probes=[];paired=[];values={}
def store02(m,i,c,metric,x):
 assert np.isfinite(x).all()
 values[m,i,c,metric]=x
 lo,hi=ci(x[1:])
 tab.append(dict(model=m,seed=i,color=c,metric=metric,value=x[0],lo=lo,hi=hi))
for m in ('S7','C7'):
 for i in range(3):
  h=refs[m,i,'redBlock']['checkpoint']
  f=np.load(cache02/f'{m}_{i}.npz');assert f['checkpoint']==h
  new=['redBlack','rim12','rim8'];z=dict(zip(new,f['train']));y=dict(zip(new,f['y'].transpose(1,0,2,3,4)))
  panels=[]
  for j in range(15):
   pth=H/f'panel_{m}_{i}_{j}.npz';meta=read(pth.with_suffix('.json'))
   assert meta['hash']==sha(pth) and meta['checkpoint']==h
   panels.append(np.load(pth)['y'][...,:384])
  for c,idx in existing.items():
   k=idx if idx<2 else idx-3
   a=np.load(base/f'{m}_{i}_{k}.npz');assert a['checkpoint']==h and a['parity']<.0021
   z[c]=a['z'][:192];y[c]=np.stack([q[idx] for q in panels])
  for c in conditions:
   def center(k):return ctr(y[k].astype(float)).transpose(1,0,2,3)
   d,g=center('Default');r,pred=center(c)
   totals=np.stack([sq(q).sum(1) for q in [d,g,r,pred,pred-r]],1)
   if c in existing:
    row=old[m,i,'9' if c=='yellow' else c]
    np.testing.assert_allclose(totals.sum(0)[2:],[float(row[k+'_sum']) for k in 'RPL'],rtol=1e-6)
   if c.startswith('rim'):
    np.testing.assert_allclose(totals,[[float(rims[m,i,c[3:],j][k]) for k in ['D','G','rimR','rimP','rimL']] for j in range(15)],rtol=1e-6)
   for j,t in enumerate(totals):raw.append(dict(model=m,seed=i,color=c,start=j,**dict(zip('DGRPL',t))))
   d0,g0,r0,p0,l0=(u@totals/32).T
   for metric,x in dict(D=d0,G=g0,R=r0,P=p0,L=l0,observed=r0/d0,predicted=p0/g0,NSE=l0/r0,error=l0/d0,cos=(p0+r0-l0)/(2*np.sqrt(p0*r0)),rms=np.sqrt(p0/r0)).items():store02(m,i,c,metric,x)
   for method in ['Default','within']:
    x=z[c if method=='within' else 'Default'].astype(float).reshape(48,4,384)[:,1:]
    for target in te:
     probe,alpha=fit(flat(x),flat(tr[target]))
     for j,source in enumerate(['observed','predicted']):
      a=probe(y[c][:,j].astype(float));t=te[target];e=a-t
      if target=='deg':
       ang=lambda v:np.arctan2(v[...,1],v[...,0])
       diff=ang(a)-ang(t);e=np.degrees(np.arctan2(np.sin(diff),np.cos(diff)))[...,None]
      for group,mask in [('all',np.ones_like(hit)),('contact',hit)]:
       n=mask.sum(1);se=(sq(e)*mask).sum(1)/e.shape[-1];ae=(np.abs(e).mean(-1)*mask).sum(1)
       rms=np.sqrt((u@se)/(u@n))
       if c in ('Default','Red') and not (c=='Default' and method=='within'):
        q=health[m,i,c,method,group,'block' if target=='xy' else 'angle',source]
        np.testing.assert_allclose(rms[0],np.degrees(q) if target=='deg' else q,rtol=.0001)
       probes.append(dict(model=m,seed=i,color=c,method=method,target=target,source=source,group=group,n=n.sum(),sse=se.sum(),alpha=alpha,mae=ae.sum()/n.sum(),rmse=rms[0]))
       store02(m,i,c,'_'.join([method,target,source,group]),rms)
  print('validated',m,i)
for m in ['S7','C7']:
 for c in conditions:
  for metric in [k[-1] for k in values if k[:3]==(m,0,c)]:store02(m,'rep',c,metric,(values[m,1,c,metric]+values[m,2,c,metric])/2)
for (m,i,c,k),x in values.items():
 for a,b in contrasts:
  if c==a:
   diff=x-values[m,i,b,k];lo,hi=ci(diff[1:])
   paired.append(dict(model=m,seed=i,color=c,baseline=b,metric=k,delta=diff[0],lo=lo,hi=hi))
for name,data in [('metrics',tab),('energies',raw),('probes',probes),('offline_changes',paired)]:write(here02/(name+'.csv'),data)
