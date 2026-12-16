from v3 import *
import pair15
from collections import Counter
from types import SimpleNamespace
from datasets.pusht_dset import ColorPairPushTDataset
C=pair15.C
f=SimpleNamespace(color_domains=C,color_seed=0,epoch_shared=SimpleNamespace(value=1))
def native(i,t,mode):
 f.color_pair_mode=mode+'_window_random'
 return ColorPairPushTDataset.pair_for(f,i,t)
def table(m,e,p,counts,source,extra):
 mat=np.array([[counts.get(a+'->'+b,0) for b in C] for a in C])
 assert mat.sum()==sum(counts.values())
 v=mat/mat.sum();a=v.sum(1);b=v.sum(0);ij=np.nonzero(v)
 entropy=-np.sum(v[ij]*np.log2(v[ij]/a[ij[0]]))
 return dict(model=m,epoch=e,p=p,origin=source,n=int(mat.sum()),rate=1-np.trace(v),entropy_bits=entropy,bayes=0 if 'ycle' in m else 1-(1-1.5*p)**2,early=1.5*p,**extra,**{a+'_'+b:mat[i,j] for i,a in enumerate(C) for j,b in enumerate(C)},**{'source_'+c:a[i] for i,c in enumerate(C)},**{'target_'+c:b[i] for i,c in enumerate(C)})
data=[];fields=[]
for m,p in dict(S7=0,P25=.25,P50=.5,P23=2/3,P75=.75,C7=1,Cycle=1,ReverseCycle=1).items():
 for e in range(1,6):
  f.epoch_shared.value=e
  cnt=Counter();same=0;common=0
  for j in range(20000):
   a,t=divmod(j,90);i,k=pair15.draw(0,e,a,t,p)
   x,y=native(a,t,'cross')
   assert i==native(a,t,'same')[0]
   common+=int(x==i);same+=int((x,y)==(i,k))
   if m=='C7':i,k=x,y
   if 'ycle' in m:i,k=x,C[(C.index(x)+(1 if m=='Cycle' else 2))%3]
   cnt[i+'->'+k]+=1
  data.append(table(m,e,p,cnt,'sampler_only',dict(legacy_C_source_equal=common/20000,legacy_C_pair_equal=same/20000)))
  root=V/'fits'/m if m in ('P23','Cycle','ReverseCycle') else folder(m)
  path=root/f'appearance_pairs_epoch_{e}.json'
  if path.exists():
   cnt=read(path)['pair_counts']
   data.append(table(m,e,p,cnt,'training',{}))
for e in [1]:
 import torch
 x,h,u,s,a,t=torch.load(V/'batch0.pt',weights_only=True)
 for m,p in [('S7',0),('P23',2/3),('C7',1),('paired_p1',1),('Cycle',1)]:
  for j,(ep,st) in enumerate(zip(a.tolist(),t.tolist())):
   i,k=pair15.draw(0,e,ep,st,p);f.epoch_shared.value=e
   if m=='C7':i,k=native(ep,st,'cross')
   if m=='Cycle':i=native(ep,st,'cross')[0];k=C[(C.index(i)+1)%3]
   fields.append(dict(model=m,index=j,episode=ep,start=st,source=i,target=k,state_action=ident([s[j].tolist(),h[j].tolist(),u[j].tolist()]),image=hashlib.sha256(x[j,C.index(i)].numpy().tobytes()).hexdigest()))
assert len(set(r['state_action'] for r in fields))==32
write('sweep.csv',data);write('draws.csv',fields)
