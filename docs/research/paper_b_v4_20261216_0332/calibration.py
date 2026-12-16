from cache4 import *
from scripts.transition_geometry import counterfactual as cf
from scripts.robustness_suite.analyse import REPLAYS
import torch,resource
torch.set_grad_enabled(False)
assert read(F/'profile.json')['candidates']==32
ts=sorted(REPLAYS.glob('train_*.npz'))[:16]
traces=[dict(np.load(p)) for p in ts]
out=[]
for m in ['C3','C7']:
 net,tr=model(m)
 for j,t in enumerate(traces[:8]):
  a=35;acts=np.stack([v['actions'][a:a+5] for v in traces]);seed=152+j
  sig=ident([sha(__file__),sha(F/'cache4.py'),sha(cp(m)),[sha(f) for f in ts],j])
  p=K/f'cal{m}_{j}.json'
  if not p.exists() or read(p)['input']!=sig:
   paths=[cf.branch(t,a,u,seed) for u in acts];goal=cf.branch(t,a,t['actions'][a:a+15],seed)
   assert all(np.array_equal(b['full_start'],goal['full_start']) for b in paths)
   b=dict(actions=acts,history_actions=t['actions'][a-10:a].reshape(2,10),history_states=goal['history_states'][None],end=np.stack([v['end'] for v in paths]))
   y,z=predict(net,tr,b,goal['history'][:,0],np.stack([v['future'][0] for v in paths]))
   g=net.encode(cf.tensor_obs(goal['future'][0][None,None],goal['end'][None,None],tr),torch.zeros(1,1,10))[0,0,0,:394].numpy()
   e=(z.astype(float)-g)**2
   save(p,dict(input=sig,model=m,start=j,episode=int(t['episode']),V=e[:,:384].mean(1).tolist(),P=e[:,384:].mean(1).tolist(),goal=goal['end'].tolist(),action_hash=ident(acts.tolist())))
  out.append(read(p));print(m,j,flush=True)
q={}
for m in ['C3','C7']:
 pooled=lambda k:np.sqrt(np.mean([np.var(r[k]) for r in out if r['model']==m]))
 v,p=pooled('V'),pooled('P');assert min(v,p)>1e-12
 q[m]=dict(V=v,P=p,q=v/p)
assert [r['goal'] for r in out[:8]]==[r['goal'] for r in out[8:]]
save('scale_lock.json',dict(claim='C2',pooled=q,multiplier=q['C7']['q']/q['C3']['q'],time=time.time(),data=out,peak_kib=resource.getrusage(0).ru_maxrss))
