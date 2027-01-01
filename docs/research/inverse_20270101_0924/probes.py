from base import *
from scipy.linalg import solve
# Use the exact historical fit and cv functions without executing the analysis driver.
src=(U/'actions.py').read_text()
exec(src[src.index('def fit('):src.index('def bank(')])
from datasets.pusht_dset import ACTION_MEAN,ACTION_STD
def labels(split):
 episodes=[];tab=[]
 for f in sorted(replay.glob(split+'_*.npz')):
  t=dict(np.load(f));e=int(t['episode']);episodes.append(e)
  for j in range(2,20):
   k=5*j;u,v=t['states'][[k,k+5]].astype(float)
   a=((t['actions'][k:k+5].astype('float32')-ACTION_MEAN.numpy())/ACTION_STD.numpy()).reshape(10)
   tab.append(dict(episode=e,transition=j,actions=a,position=v[2:4],displacement=v[2:4]-u[2:4],agent=v[:2]-u[:2],orientation=[np.sin(v[4]),np.cos(v[4])],contact=[float(t['contact'][k:k+5].any())],current=u[2:5]))
 assert len(set(episodes))==len(episodes)==(48 if split=='train' else 15)
 return {k:np.array([r[k] for r in tab]) for k in tab[0]}
train,test=labels('train'),labels('val')
assert not set(train['episode'])&set(test['episode'])
def load02(m,i,c,t):
 file=store/f'{m}_{i}_{c}.npz';meta=read(file.with_suffix('.json'))
 assert meta['digest']==sha(file) and meta['checkpoint']==read(selection(m,i))['checkpoint_metrics']['5']['sha256']
 assert max(meta['deviation'].values(),default=0)<.002
 d=dict(np.load(file));idx={(int(e),int(j)):n for n,(e,j) in enumerate(zip(d['episode'],d['transition']))}
 assert len(idx)==len(d['episode'])==len(t['episode'])
 order=[idx[e,j] for e,j in zip(t['episode'],t['transition'])]
 q={k:v[order].astype(float) for k,v in d.items()}
 for src,l in [('actions','actions'),('physical_state','current')]:np.testing.assert_allclose(q[src],t[l],atol=2e-5,rtol=1e-6)
 np.testing.assert_allclose(q['physical_delta'][:,:2],t['displacement'],atol=.0001)
 np.testing.assert_array_equal(q['contact'].ravel(),t['contact'].ravel())
 assert q['z'].shape==(len(order),384)
 return q
def run(m,i):
 tr=load02(m,i,'train',train);out=[];epi=[]
 val={col:load02(m,i,c,test) for c,col in zip(p.colors,['Default','Red'])}
 for k in ['episode','transition','actions','physical_state','physical_delta','contact']:np.testing.assert_array_equal(val['Default'][k],val['Red'][k])
 def features(d,s,t,name):
  if name=='agent':return t['agent']
  dz=d['next_z']-d['z'] if s=='observed' else d['predicted_delta']
  if name=='endpoint':return d['z']+dz
  return np.c_[t['agent'],dz] if name=='nested' else dz
 def lab(d,t,k):return d['actions'] if k=='actions' else t[k].astype(float)
 for name,targets in [('delta',['actions','displacement','contact']),('endpoint',['position','orientation']),('agent',['actions','displacement']),('nested',['actions','displacement'])]:
  x=features(tr,'observed',train,name)
  ts=[lab(tr,train,k) for k in targets];y=np.concatenate(ts,axis=1)
  # Cache identical design factorizations across targets. Select penalty per target.
  fold=np.searchsorted(np.unique(train['episode']),train['episode'])%5
  opts=[.1,10,100,1000,10000];err=[]
  slices=np.cumsum([0]+[a.shape[1] for a in ts])
  for l in opts:
   loss=0
   for j in range(5):
    mask=fold!=j;w,b=fit(x[mask],y[mask],l)
    loss=loss+((x[~mask]@w+b-y[~mask])**2).sum(0)
   err.append([loss[a:b].sum() for a,b in zip(slices,slices[1:])])
  for target,t,n in zip(targets,ts,np.argmin(err,axis=0)):
   alpha=opts[n];w,b=fit(x,t,alpha)
   if name=='delta' and target=='actions':
    w0,b0,l0=cv(x,t,train['episode']);assert l0==alpha and np.array_equal(w,w0) and np.array_equal(b,b0)
   for color,v in val.items():
    truth=lab(v,test,target)
    for source in (['observed'] if name=='agent' else ['observed','predicted']):
     a=features(v,source,test,name)@w+b;dif=a-truth
     if target=='orientation':
      ang=lambda u:np.arctan2(*u.T)
      dif=np.rad2deg(np.angle(np.exp(1j*(ang(a)-ang(truth)))))[:,None]
     hit=test['contact'].ravel()>0
     for subset,h in [('all',np.ones_like(hit)),('contact',hit),('free',~hit)]:
      if target=='contact' and subset!='all':continue
      key=dict(model=m,seed=i,color=color,readout=name,target=target,source=source,subset=subset)
      ids=np.unique(test['episode'][h]);dim=dif.shape[1]
      for e in ids:
       mask=h&(test['episode']==e);u=truth[mask];r=dif[mask]
       epi.append(dict(**key,episode=e,n=len(r),dim=dim,sse=(r**2).sum(),sae=np.abs(r).sum(),sy=json.dumps(u.sum(0).tolist()),sy2=(u**2).sum(),correct=int(((a[mask]>=.5)==u).sum()) if target=='contact' else 0))
      sse=(dif[h]**2).sum();sst=((truth[h]-truth[h].mean(0))**2).sum()
      use=target not in ['orientation','contact'] and not(target=='displacement' and subset=='free') and sst>1e-10
      out.append(dict(**key,n=h.sum(),episodes=len(ids),train_n=len(t),train_episodes=48,penalty=alpha,SSE=sse,SST=sst if target!='orientation' else '',R2=1-sse/sst if use else '',RMSE=np.sqrt((dif[h]**2).mean()),MAE=abs(dif[h]).mean(),accuracy=((a[h]>=.5)==truth[h]).mean() if target=='contact' else '',brier=(dif[h]**2).mean() if target=='contact' else ''))
 for r in out:
  if r['readout']=='nested':
   z=next(u for u in out if u['color']==r['color'] and u['subset']==r['subset'] and u['target']==r['target'] and u['readout']=='agent')
   r['agent_SSE']=z['SSE'];r['incremental_R2']=1-r['SSE']/z['SSE'] if z['SSE']>1e-9 and r['R2']!='' else ''
 write(store/f'episodes_{m}_{i}.csv',epi);write(store/f'probes_{m}_{i}.csv',out)
 print(m,i,[r['R2'] for r in out if (r['target'],r['readout'],r['source'],r['subset'])==('actions','delta','observed','all')])
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
