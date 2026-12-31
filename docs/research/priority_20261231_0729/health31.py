from design import *
from scipy.stats import rankdata
from scipy.linalg import solve
def flat(x):return x.reshape(-1,x.shape[-1])
def fit(x,y):
 def train(idx,a):
  u=x[idx].mean(0);v=y[idx].mean(0);z=x[idx]-u;K0=z@z.T
  coef=z.T@solve(K0+np.eye(len(z))*a*K0.trace()/len(z),y[idx]-v,assume_a='pos')
  return lambda w:(w-u)@coef+v
 fold=np.repeat(np.arange(48)%6,3)
 opts=[.001,.01,.1,1,10]
 a=min(opts,key=lambda q:sum(sq(train(fold!=k,q)(x[fold==k])-y[fold==k]).sum() for k in range(6)))
 return train(fold>=0,a),a
def labels(s,t,a,c):
 return dict(block=t[...,2:4],agent=t[...,:2],delta=t[...,2:4]-s[...,2:4],angle=np.stack([np.cos(t[...,4]),np.sin(t[...,4])],-1),action=a.reshape(*s.shape[:-1],10),contact=c.any(-1)[...,None].astype(float))
def erank(x):
 x=ctr(flat(x));s=np.linalg.eigvalsh(x.T@x);s=s[s>1e-10];s/=s.sum();return float(np.exp(-np.sum(s*np.log(s))))
def main():
 src=W/'attenuation_0707';times=np.load(src/'times.npy')
 train=sorted((B/'C7/contact_diagnostics/replays').glob('train_*.npz'))
 episodes=[int(np.load(f)['episode']) for f in train]
 val=[int(np.load(read(bank/f'start_{j:03}.json')['source'])['episode']) for j in range(15)]
 assert len(set(episodes))==48 and len(set(val))==15 and not set(episodes)&set(val)
 def stack(k):return np.stack([np.load(f)[k][ts[:-1,None]+np.arange(5)] for ts,f in zip(times,train)])
 b=[bankdata(j) for j in range(15)];targets=labels(*[np.stack([x[k] for x in b]).astype(float) for k in ['start','end','actions','contact']])
 hit=targets['contact'][...,0].astype(bool);w=np.vstack([np.full(15,1/15),weights(val)])
 results=[];raw=[];paired=[];ranks=[]
 for m,i in fits:
  f=dst(m,i,309645)
  if not f.exists():continue
  meta=read(f.with_suffix('.json'));assert sha(f)==meta['cache']
  z=np.load(f);s=z['train_states'].astype(float).reshape(48,4,7)
  tr=labels(s[:,:-1],s[:,1:],stack('actions'),stack('contact'))
  for col in range(2):
   for k in ['Default','within']:
    if not col and k=='within':continue
    tt=z['train'][col if k=='within' else 0].astype(float).reshape(48,4,384)
    mode=dict(model=m,seed=i,color=['Default','Red'][col],trained=k)
    y=z['y'][:,col].astype(float);cur=z['current'][col,:,None].astype(float)
    if k=='Default':ranks.append(dict(**mode,observed=erank(y[:,0]),predicted=erank(y[:,1]),app=meta['app'],state=meta['state'],F=meta['F']))
    for t,v in tr.items():
     change=t in ('delta','action','contact');x=np.diff(tt,axis=1) if change else tt[:,1:]
     probe,alpha=fit(flat(x),flat(v))
     comparison={}
     for idx,source in enumerate(['observed','predicted']):
      pred=probe(y[:,idx]-cur if change else y[:,idx]);truth=targets[t]
      e=pred-truth
      if t=='angle':
       ang=lambda v:np.arctan2(v[...,1],v[...,0])
       d=ang(pred)-ang(truth);e=np.arctan2(np.sin(d),np.cos(d))[...,None]
      for group,mask in [('all',np.ones_like(hit)),('contact',hit),('free',~hit)]:
       key=dict(**mode,target=t,group=group);n=mask.sum(1)
       se=(sq(e)*mask).sum(1)/e.shape[-1];ae=(np.abs(e).mean(-1)*mask).sum(1)
       ab=truth[mask];var=ab.var(0).mean();auc=None
       if t=='contact' and group=='all':
        r=rankdata(pred.flatten());l=hit.sum();auc=(r[hit.flatten()].sum()-l*(l+1)/2)/(l*(hit.size-l))
       acc=((pred[...,0]>=.5)==hit) if t=='contact' else None
       val0=np.sqrt((w@se)/(w@n));lo,hi=ci(val0[1:])
       results.append(dict(**key,source=source,alpha=alpha,n=int(n.sum()),sse=se.sum(),sst=var*n.sum(),mae=ae.sum()/n.sum(),rmse=val0[0],lo=lo,hi=hi,r2=1-se.sum()/n.sum()/var if t not in ['angle','contact'] and var>(1e-6 if t=='action' else 1) else None,auc=auc,accuracy=acc[mask].mean() if acc is not None else None))
       for j in range(15):raw.append(dict(**key,source=source,start=j,n=n[j],sse=se[j],sae=ae[j]))
       if idx==0:comparison[group]=val0
       else:
        diff=val0-comparison[group];lo,hi=ci(diff[1:])
        paired.append(dict(**key,obs=comparison[group][0],pred=val0[0],change=diff[0],lo=lo,hi=hi))
  print(m,i)
 for name,tab in [('health',results),('probe_errors',raw),('compatibility',paired),('rank',ranks)]:write(here/(name+'.csv'),tab)
if __name__=='__main__':main()
