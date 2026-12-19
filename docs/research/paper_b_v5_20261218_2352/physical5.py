from env5 import *
check()
sys.path.insert(0,str(F))
import probes4 as l
lib=l.lib
from datasets.pusht_dset import ACTION_MEAN,ACTION_STD
from scipy.linalg import solve
def replay(split):
 ts=[dict(np.load(p)) for p in sorted((B/'C7/contact_diagnostics/replays').glob(split+'_*.npz'))]
 states=np.stack([t['states'][::5] for t in ts]).astype(float)
 a=np.stack([t['actions'] for t in ts]).astype(float)
 contact=np.stack([t['contact'] for t in ts]).reshape(len(ts),20,5).any(-1)
 return states,((a-ACTION_MEAN.numpy())/ACTION_STD.numpy()).reshape(len(ts),20,10),contact,np.array([int(t['episode']) for t in ts])
def labels(s,t,act):
 return dict(block=t[:,2:4],agent=t[:,:2],angle=np.c_[np.cos(t[:,4]),np.sin(t[:,4])],displacement=t[:,2:4]-s[:,2:4],actions=act)
def flatten(a):return a.reshape(-1,a.shape[-1])
def samples(m,c):
 if m in ['S6','C7-SG','S7-SG']:
  p=(Z if m=='S6' else V)/f'{m}_0.npz'
  assert sha(p)==read(p.with_suffix('.json'))['cache']
  tr=c=='train';s,a,co,ids=replay('train' if tr else 'val');end=19 if tr else 20
  with np.load(p) as z:
   if tr:
    v=z['tr'].reshape(48,18,384);x,y,pred=flatten(v[:,:-1]),flatten(v[:,1:]),None
   else:x,y,pred=z[c];np.testing.assert_array_equal(ids.repeat(18),z['ep'])
  return x.astype(float),y.astype(float),pred,flatten(s[:,2:end]),flatten(s[:,3:end+1]),flatten(a[:,2:end]),co[:,2:end].flatten(),ids.repeat(end-2)
 q,_=lib['load'](m,c);s,co=l.labels(q,c)
 ts=lib['tr' if c=='train' else 'val']
 t=np.stack([ts[int(i)]['states'][5*int(j)+5] for i,j in zip(q['episode'],q['transition'])])
 p,k=lib['gate'].cache(m,0,c)
 with np.load(p) as z:pred=None if c=='train' else q['z']+z[k+'predicted_delta']
 if c=='train':
  keep=q['transition']<19
  return q['z'][keep],q['next_z'][keep],None,s[keep],t[keep],q['actions'][keep],co[keep],q['episode'][keep]
 return q['z'],q['next_z'],pred,s,t,q['actions'],co,q['episode']
out=[]
for m in ['C7','S7','D7','C7-SG','C4','C5','C6','D4','D5','D6','S6','S7-SG']:
 if '-' in m and not (V/f'{m}_0.json').exists():continue
 x,y,_,s,t,a,co,ids=samples(m,'train');targets=labels(s,t,a)
 fits={k:lib['cv'](y if k in ['block','agent','angle'] else y-x,v,ids) for k,v in targets.items()}
 ag=t[:,:2]-s[:,:2]
 nested=[lib['cv'](q[co],targets['displacement'][co],ids[co]) for q in [ag,np.c_[ag,y-x]]]
 def measure(color,bank0,x,y,pred,s,t,a,co):
  ag=t[:,:2]-s[:,:2]
  for name,z in [('observed',y),('predicted',pred)]:
   z=z.astype(float)
   for k,v in labels(s,t,a).items():
    w,b,lam=fits[k];est=(z if k in ['block','agent','angle'] else z-x)@w+b
    err=est-v
    if k=='angle':
     d=np.arctan2(est[:,1],est[:,0])-t[:,4];err=np.arctan2(np.sin(d),np.cos(d))[:,None]
    for group,mask in [('all',np.ones(len(s),bool)),('contact',co),('free',~co)]:
     if not mask.any():continue
     e=sq(err[mask]);row=dict(model=m,bank=bank0,color=color,source=name,target=k,group=group,n=len(e),sse=e.sum(),mae=np.sqrt(e).mean(),rmse=np.sqrt(e.mean()),ridge=lam)
     if k=='displacement' and group=='contact':
      base,full=[sq((xx@ww+bb-v)[mask]).sum() for xx,(ww,bb,_) in zip([ag,np.c_[ag,z-x]],nested)]
      row.update(base=base,full=full,partial=1-full/base if base>1e-12 else None)
     out.append(row)
 for c in ['default','redBlock']:
  x1,y1,p1,s1,t1,a1,co1,vi=samples(m,c)
  assert not set(vi)&set(ids)
  measure(c,'temporal',x1,y1,p1,s1,t1,a1,co1)
 path=H/f'physical_{m}.npz'
 if path.with_suffix('.json').exists():
  assert sha(path)==read(path.with_suffix('.json'))['hash']
  bs=[l.original(j)[0] for j in range(15)]
  orig=np.concatenate([b['history_states'][:,-1] for b in bs]);end=np.concatenate([b['end'] for b in bs]);aa=np.concatenate([b['actions'] for b in bs]);con=np.concatenate([b['contact'].any(1) for b in bs]);aa=((aa-ACTION_MEAN.numpy())/ACTION_STD.numpy()).reshape(-1,10)
  for c,label in enumerate(['default','redBlock','violet']):
   arr=np.load(path)['z'][:,c].transpose(1,0,2,3).reshape(3,-1,384).astype(float)
   measure(label,'H1',*arr,orig,end,aa,con)
 print(m,len(out))
write(X/'physical_probes.csv',out)
