from decision import *
import torch
from planning.objectives import create_objective_fn
native=create_objective_fn(1,2,'staged')
def cost(t,g):
 def wrap(x):return dict(visual=x[:,:384][:,None,None],proprio=x[:,384:][:,None])
 q=torch.tensor(t,dtype=torch.float32);tgt=torch.tensor(np.repeat(g[None],32,0),dtype=q.dtype)
 return native(wrap(q),wrap(tgt),0).numpy()
out=[];a=rows(X/'decision_candidates.csv')
for ref in refrows():
 m=ref['model'];i=ref['seed']
 r=[t for t in a if t['model']==m and t['seed']==i]
 if not r:continue
 p=cache(m,int(i));z=np.load(p);diffs=[];switch=[]
 for j in range(15):
  for c,k in enumerate('DR'):
   for kind,t in zip(['obs','pred'],z[f'1_{j}_{c}'][1:]):
    orig=cost(t,z[f'goal{j}_{c}'][0]);cur=np.array([float(v[kind+'_'+k]) for v in r[j*32:j*32+32]])
    np.testing.assert_allclose(orig,cur,rtol=1e-4,atol=1e-6)
    diffs.append(abs(orig-cur).max())
    if not np.array_equal(best(orig),best(cur)):switch.append([j,k,kind])
 out.append(dict(model=m,seed=i,max_abs=float(max(diffs)),mismatch=switch))
save(X/'production_check.json',out)
print('checked',len(out),'different top',sum(len(x['mismatch']) for x in out))
