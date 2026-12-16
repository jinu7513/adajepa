from v3 import *
import gate
from scipy.linalg import solve
from datasets.pusht_dset import ACTION_MEAN,ACTION_STD,PROPRIO_MEAN,PROPRIO_STD
def load(m,c,i=0):
 p,k=gate.cache(m,i,c)
 with np.load(p) as z:
  q={t:z[k+t].astype(float) for t in ['z','next_z','actions','episode','physical_state','physical_delta','transition']}
 traces=tr if c=='train' else val
 h=np.stack([traces[int(a)]['states'][5*int(b)] for a,b in zip(q['episode'],q['transition'])])
 np.testing.assert_allclose(h[:,2:5],q['physical_state'],atol=1e-4)
 u=np.stack([traces[int(a)]['actions'][5*int(b):5*int(b)+5] for a,b in zip(q['episode'],q['transition'])])
 np.testing.assert_allclose(((u-ACTION_MEAN.numpy())/ACTION_STD.numpy()).reshape(-1,10),q['actions'],atol=2e-5)
 d=q['next_z']-q['z'];prop=(h[:,[0,1,5,6]]-PROPRIO_MEAN.numpy())/PROPRIO_STD.numpy()
 return q,dict(delta=d,current=q['z'],proprio=prop,combined=np.c_[d,prop],block_delta=d,block_pos=q['z'],block_angle=q['z'])
def target(q,k):
 if k=='block_delta':return q['physical_delta'][:,:2]
 if k=='block_pos':return q['physical_state'][:,:2]
 if k=='block_angle':
  a=q['physical_state'][:,2];return np.c_[np.sin(a),np.cos(a)]
 return q['actions']
def fit(x,y,lam):
 mu=x.mean(0);s=x.std(0);s[s<1e-12]=1
 a=(x-mu)/s;u=y.mean(0)
 w=solve(a.T@a+lam*np.eye(a.shape[1]),a.T@(y-u),assume_a='pos')/s[:,None]
 return w,u-mu@w
def cv(x,y,ids):
 folds=np.searchsorted(np.unique(ids),ids)%5
 errs=[]
 for l in [.1,10,100,1000,10000]:
  e=0
  for i in range(5):
   a=folds!=i;w,b=fit(x[a],y[a],l);e+=sq(x[~a]@w+b-y[~a]).sum()
  errs.append(e)
 l=[.1,10,100,1000,10000][np.argmin(errs)]
 return (*fit(x,y,l),l)
def bank(m):
 p=(W/'action_offset_cache14' if m.endswith('7') else Z)/f'{m}_0.npz'
 if not p.exists():return
 h=read(p.parent/'files.json')[str(p)] if m.endswith('7') else read(p.with_suffix('.json'))['cache']
 assert sha(p)==h
 with np.load(p) as f:return np.array([[f[f'1_{j}_{c}'] for j in range(15)] for c in range(2)],float)
def spaces(m,x,w):
 z=bank(m)
 if z is None:return []
 u,s,_=np.linalg.svd(w,full_matrices=False);k=int((s>1e-8*s[0]).sum())
 if not k:return []
 pcs=np.linalg.svd(ctr(x),full_matrices=False)[2][:k].T
 rng=np.random.default_rng(1216)
 bases=[u[:,:k],pcs]+[np.linalg.qr(rng.normal(size=(384,k)))[0] for _ in range(100)]
 np.savez(D/f'basis_{m}.npz',bases=bases,s=s,mean=x.mean(0))
 stats=[]
 for c,col in enumerate(['default','redBlock']):
  a,b=ctr(z[c,:,1,:,:384]).reshape(-1,384),ctr(z[c,:,2,:,:384]).reshape(-1,384)
  for i,t in enumerate(bases):
   r,v=a@t,b@t;en=lambda x:sq(x).mean()
   stats.append(dict(model=m,color=col,space=['row','PCA'][i] if i<2 else 'random',draw=i-2,k=k,threshold=1e-8*s[0],singular=json.dumps(s.tolist()),actual=en(r),pred=en(v),share=en(r)/en(a),pred_share=en(v)/en(b),error=en(v-r),NSE=en(v-r)/en(r),cos=(r*v).sum()/np.linalg.norm(r)/np.linalg.norm(v)))
 return stats
def replays(split):
 ts=[dict(np.load(p)) for p in sorted((B/'C7/contact_diagnostics/replays').glob(split+'_*.npz'))]
 return {int(t['episode']):t for t in ts}
tr=replays('train');val=replays('val')
out=[];sub=[]
for m in gate.primary+['S7']+[a+str(i) for a in 'DC' for i in range(4)]:
 cache=D/f'action_{m}.json'
 if not cache.exists():
  q,x=load(m,'train');vs={c:load(m,c) for c in gate.colors}
  assert len(np.unique(q['episode']))==48
  ans=[];ss=[]
  for k,X in x.items():
   y=target(q,k);w,b,l=cv(X,y,q['episode'])
   if k=='delta':ss=spaces(m,X,w)
   for c,(r,h) in vs.items():
    t=target(r,k);pr=h[k]@w+b
    assert np.array_equal(r['episode'],np.repeat(np.unique(r['episode']),18))
    perm=np.roll(t.reshape(15,18,-1),1,0).reshape(t.shape)
    for j in ([-1] if k.startswith('block') else range(-1,5)):
     sl=slice(None) if j<0 else slice(j*2,j*2+2)
     mse=lambda v:np.mean(v[:,sl]**2)
     err=mse(pr-t);den=mse(t-t.mean(0))
     ans.append(dict(model=m,seed=0,color=c,probe=k,control=j,alpha=l,MSE=err,R2=1-err/den,mean_MSE=mse(t-y.mean(0)),shuffle_R2=1-mse(pr-perm)/den,variance=sq(ctr(h['current'])).mean(),copy=sq(h['delta']).mean()))
  save(cache,[ans,ss])
 a,b=read(cache);out.extend(a);sub.extend(b)
 write('actions.csv',out);write('subspaces.csv',sub);print(m,flush=True)
