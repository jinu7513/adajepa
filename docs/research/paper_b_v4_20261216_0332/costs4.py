from cache4 import *
import torch,offsets
from planning.objectives import create_objective_fn
from collections import defaultdict
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore',message='Using a target size.*')
native=create_objective_fn(1,2,'staged')
def parts(x,g,step):
 a=torch.tensor(x,dtype=torch.float32);b=torch.tensor(g,dtype=torch.float32).reshape(1,1,394).expand(len(x),1,394)
 split=lambda t:dict(visual=t[:,:,:384].unsqueeze(2),proprio=t[:,:,384:])
 val=native(split(a),split(b),step)
 T=a.shape[1];w=torch.tensor([2.**i for i in range(T)]);w=w/w.sum()
 def term(x,y):
  if step is not None and step<T-1:return ((x[:,-1:]-y)**2).flatten(1).mean(1)
  return (((x-y)**2).flatten(2).mean(2)*w).mean(1)
 v,p=[term(x,y) for x,y in zip(split(a).values(),split(b).values())]
 assert torch.equal(val,v+p) and torch.equal(val.argsort(),(v+p).argsort())
 return v,p
x=np.arange(32*6*394).reshape(32,6,394);g=np.zeros(394)
assert torch.equal(parts(x,g,5)[0],parts(x,g,None)[0]) and not torch.equal(parts(x,g,4)[0],parts(x,g,5)[0])
scale=read('scale_lock.json')['multiplier']
order=lambda x:x.argsort().numpy()
best=lambda x:set(np.flatnonzero(x.numpy()==x.min().item()))
out=[];iv=[];est=[];cand=[]
for H in [1,5]:
 for m in (['C3','C7','C1','C5'] if H==1 else ['C3','C7']):
  f=source(m)
  for j in range(15):
   b,_=original(j)
   if H==5:
    path=K/f'H5_{m}_{j}.npz'
    assert sha(path)==read(path.with_suffix('.json'))['hash']
    b=dict(np.load(path))
   phys=offsets.physical(b['end'].astype(float),b['goal_state'].astype(float))
   a=phys['block'].argmin()
   for c,col in enumerate(['default','red']):
    if H==1:
     y,z=f[f'1_{j}_{c}'][1:, :,None,:];g=f[f'goal{j}_{c}'][0]
    else:y,z,g=[b[k+str(c)] for k in ['y','z','goal']]
    for stage,step in ([('endpoint',None)] if H==1 else [('terminal',0),('all',7)]):
     key=dict(model=m,seed=0,start=j,color=col,H=H,stage=stage,T=y.shape[1],step=step)
     for kind,x in [('true',y),('predicted',z)]:
      v,p=parts(x,g,step);total=v+p
      if kind=='true':truth=total.numpy().astype(float)
      V,P=v.double().numpy(),p.double().numpy();r,s=order(total),order(p);i=r[0]
      vv,pp=V.var(),P.var();cov=np.mean(ctr(V[:,None])*ctr(P[:,None]));var=(V+P).var()
      assert np.isclose(vv+pp+2*cov,var,rtol=1e-10,atol=1e-22)
      div=lambda x,y:x/y if y else ''
      out.append(dict(**key,kind=kind,sdV=np.sqrt(vv),sdP=np.sqrt(pp),ratio=div(np.sqrt(vv),np.sqrt(pp)),cov=cov,correlation=div(cov,np.sqrt(vv*pp)),total_variance=var,tiny=int(var<1e-12),visual_share=div(vv+cov,var),proprio_share=div(pp+cov,var),chosen=i,p_only=s[0],switch=int(i!=s[0]),ties=len(best(total)),tiesP=len(best(p)),best_overlap=int(bool(best(total)&best(p))),top5=len(set(r[:5])&set(s[:5]))/5,rank=spearmanr(total.numpy(),P).statistic if pp and var else '',margin=float(total[r[1]]-total[i]),best_block=a,Vgap=V[i]-V[a],Pgap=P[i]-P[a]))
      cand.append(dict(**key,kind=kind,V=json.dumps(V.tolist()),P=json.dumps(P.tolist()),block=json.dumps(phys['block'].tolist()),pose=json.dumps(phys['pose'].tolist())))
     costs=dict(native=total,proprio=p,visual=v)
     if m in ['C3','C7']:costs['scale']=(scale if m=='C3' else 1/scale)*v+p
     for name,loss in costs.items():
      k=order(loss)[0];reg=lambda x:x[k]-x.min()
      iv.append(dict(**key,variant=name,selected=k,changed=int(i!=k),ties=len(best(loss)),block=reg(phys['block']),pose=reg(phys['pose']),native=reg(truth),native_rel=div(reg(truth),np.ptp(truth)),dblock=phys['block'][k]-phys['block'][i],dpose=phys['pose'][k]-phys['pose'][i],dnative=truth[k]-truth[i]))
  print(H,m)
w=paired(range(15))
def analyze(data,by,metrics,claim):
 groups=defaultdict(list)
 for row in data:groups[tuple(row[k] for k in by)].append(row)
 for key,rs in groups.items():
  assert [r['start'] for r in rs]==list(range(15))
  for k in metrics:
   a=np.array([r[k] for r in rs])
   if a.dtype.kind=='U':continue
   def report(x,m):
    loo=(x.sum()-x)/14
    est.append(dict(claim=claim,scope='retrospective',**dict(zip(by,(m,*key[1:]))),seed=0,metric=k,n=15,loo_min=loo.min(),loo_max=loo.max(),**summary(w@x)))
   report(a,key[0])
   if key[0]=='C7':report(a-np.array([r[k] for r in groups[('C3',*key[1:])]]),'C7-C3')
by=['model','color','H','stage']
analyze(out,by+['kind'],['switch','best_overlap','visual_share','sdV','sdP','top5','rank','margin'],'C1')
analyze(iv,by+['variant'],['changed','block','pose','native','native_rel','dblock','dpose','dnative'],'C2')
tab('cost_components.csv',out,'C1');tab('cost_candidates.csv',cand,'C1');tab('cost_interventions.csv',iv,'C2');write('cost_intervals.csv',est)
