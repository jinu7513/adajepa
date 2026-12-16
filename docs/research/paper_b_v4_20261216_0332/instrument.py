"""Isolated observer for the authorized native training loop."""
from base4 import *
import torch,random,contextlib
from functools import lru_cache
marks={0,1,10,11,25,50,100,300,1000,3000,61929,185787,309645}
@lru_cache(None)
def probe():
 p=D/'palette_v3.pt';assert sha(p)==read(U/'manifest.json')['palette']
 return torch.load(p,map_location='cpu',weights_only=True)[:,:,:3]
def fingerprint(x):return hashlib.sha256(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
@contextlib.contextmanager
def safe(net):
 a=random.getstate();b=np.random.get_state()
 flags=[(m,m.training) for m in net.modules()]
 buffers=[(v,v.clone()) for v in net.buffers()]
 try:
  with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []),torch.no_grad():
   net.eval();yield
 finally:
  for m,t in flags:m.training=t
  random.setstate(a);np.random.set_state(b)
  assert all(torch.equal(v,x) for v,x in buffers)
def measure(net,x=None):
 with safe(net):
  if x is None:x=probe()
  dev=next(net.encoder.parameters()).device
  z=torch.cat([net.encoder(net.encoder_transform(t.to(dev))).reshape(len(t),384).cpu() for t in x.flatten(0,2).split(12)]).reshape(*x.shape[:3],384).double()
  h=z[:,:3];m=h.mean(2);energy=lambda x:float(x.square().sum(-1).mean())
  a=energy(h-m[:,:,None]);s=energy(m-m.mean((0,1)));v=energy(h-h.mean((0,1,2)))
  assert np.isclose(a+s,v,rtol=1e-10,atol=1e-14)
  return dict(app=a,state=s,total=v,F=a/v if v else None,transition=energy(h[:,1:]-h[:,:-1]),action=energy(z[:,3:]-z[:,3:].mean(1,keepdim=True)),tiny=v<1e-8)
def capture(tr,net,model,when,losses=None,obs=None,act=None):
 step=int(tr.optimizer_steps)
 if step not in marks or (when=='after' and step!=309645):return
 path=K/'observations'/model;path.mkdir(parents=True,exist_ok=True)
 marker=path/f'{step}.json'
 if marker.exists():return
 with safe(net):
  result=measure(net)
  result.update(step=step,model=model,timing=when,weights=ident([fingerprint(p) for p in net.encoder.parameters()]),probe=sha(D/'palette_v3.pt'),rng=fingerprint(torch.get_rng_state()),gpu_rng=fingerprint(torch.cuda.get_rng_state()) if torch.cuda.is_available() else None)
  if obs is not None:
   result.update(history=fingerprint(obs['visual']),target=fingerprint(obs['visual_target']),action_hash=fingerprint(act),proprio_hash=fingerprint(obs['proprio']),history_slots=[0,5,10],target_slots=[5,10,15],loss_step=step if when=='before' else step-1,loss={k:float(v.detach().mean()) for k,v in losses.items() if torch.is_tensor(v)})
  if step in (0,100,300,1000,3000) and shutil.disk_usage(K).free>30*1024**3:
   tmp=path/f'{step}.tmp';final=path/f'{step}.pt'
   opt=lambda o:o.state_dict() if o is not None else None
   torch.save(dict(net=net.state_dict(),inv=tr.factorial_inverse_head.state_dict(),opt=[opt(getattr(tr,k)) for k in ['encoder_optimizer','predictor_optimizer','action_encoder_optimizer','factorial_inverse_optimizer']],step=step,random=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),tmp)
   tmp.replace(final);result['archive']=sha(final)
  save(marker,result)
