from bank15 import *
import fcntl
from scripts.robustness_suite.analyse import load_model,OmegaConf
from scripts.transition_geometry.counterfactual import tensor_obs
lock=open(V/'rollout.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
torch.set_grad_enabled(False);torch.set_num_threads(1)
def cost(x,g):return sq(x[...,:384]-g[:384])/384+sq(x[...,384:]-g[384:])/10
def go(m,i):
 cfg=OmegaConf.load(folder(m,i)/'hydra.yaml');ck=cp(m,i)
 assert sha(ck)==read(folder(m,i)/'selection.json')['checkpoint_metrics']['5']['sha256']
 net=load_model(ck,cfg,1,torch.device('cpu')).eval()
 for j in range(15):
  p=V/'rollout'/f'{m}_{i}_{j}.json'
  if p.exists():continue
  b=bank(j);results=[];errs={}
  for ci,c in enumerate(['default','redBlock']):
   obs,act,tr=five.inputs(b,ci,cfg,'cpu')
   hist=net.encode({k:v[:1] for k,v in obs.items()},act[:1,:3])[:,:,0,:394].expand(32,-1,-1)
   emb=net.encode_act(act)
   def encode(x,s):
    return net.encode(tensor_obs(x,s,tr),torch.zeros(*x.shape[:2],10))[:,:,0,:394]
   goal=encode(b['goal'][ci][None,None],b['goal_state'][None,None])[0,0].numpy().astype(float)
   y=torch.cat([encode(b['future'][k:k+4,:,ci],b['states'][k:k+4,4::5]) for k in range(0,32,4)])
   tf=torch.cat((hist,y),1);ar=hist
   if ci==0:aux=tf[...,384:]
   else:torch.testing.assert_close(aux,tf[...,384:])
   for h in range(5):
    for mode in ['TF','AR']:
     x=tf[:,h:h+3] if mode=='TF' else ar
     pred=net.predict(torch.cat([x,emb[:,h:h+3]],-1)[:,:,None,:])[:,-1,0,:394]
     if mode=='AR':ar=torch.cat([ar[:,1:],pred[:,None]],1)
     yy=y[:,h].numpy().astype(float);pr=pred.numpy().astype(float)
     yy0=yy[:,:384];pp=pr[:,:384];base=x[:,-1,:384].numpy().astype(float) if mode=='TF' else hist[:,-1,:384].numpy().astype(float)
     true=cost(yy,goal);est=cost(pr,goal);idx=est==est.min()
     r=ctr(yy0);v=ctr(pp)
     if not ci:errs[mode,h]=(r,v)
     rd,vd=errs[mode,h]
     avg=lambda z:sq(z).mean()
     results.append(dict(model=m,seed=i,start=j,H=h+1,mode=mode,color=c,err=avg(pp-yy0),copy=avg(base-yy0),action=avg(r),power=avg(v),dot=(r*v).sum(-1).mean(),response=avg(r-v),A=avg(r-rd),E=avg(v-vd-r+rd),goal_mse=np.mean((true-est)**2),regret=(true[idx].mean()-true.min())/np.ptp(true)))
    if not h:np.testing.assert_allclose(results[-1]['err'],results[-2]['err'])
  save(p,results);print(m,i,j,flush=True)
 data=[r for f in sorted((V/'rollout').glob('??_?_*.json')) for r in read(f)]
 write('rollout_starts.csv',data);out=[]
 for model,s,h,mode,c in sorted(set(tuple(r[k] for k in ('model','seed','H','mode','color')) for r in data)):
  g=[r for r in data if (r['model'],r['seed'],r['H'],r['mode'],r['color'])==(model,s,h,mode,c)]
  if len(g)!=15:continue
  v={k:np.mean([r[k] for r in g]) for k in list(g[0])[6:]}
  out.append(dict(model=model,seed=s,H=h,mode=mode,color=c,mse=v['err']/384,Q=v['err']/v['copy'],NSE=v['response']/v['action'],cos=v['dot']/np.sqrt(v['power']*v['action']),tracking=v['E']/v['A'] if c=='redBlock' else 'NA',**v))
 write('rollout.csv',out)
for i,m in itertools.product(range(3),['D7','S7','C7']):go(m,i)
