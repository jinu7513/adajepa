from local15 import *
import torch,contextlib,random
from functools import lru_cache
marks=(0,10,25,50,100,300,500,1000,3000,3*61929-1,5*61929-1)
def flat(p):return torch.cat([v.detach().flatten() for v in p])
@lru_cache(None)
def inputs():
 assert sha(V/'probe.pt')==read(Y/'probe.json')['sha']
 return torch.load(V/'probe.pt',map_location='cpu',weights_only=True)
@contextlib.contextmanager
def preserve(net):
 py=random.getstate();npstate=np.random.get_state()
 buffers=[(b,b.clone()) for b in net.buffers()]
 try:
  with torch.random.fork_rng(devices=[0] if torch.cuda.is_available() else []):yield
 finally:
  random.setstate(py);np.random.set_state(npstate)
  for b,x in buffers:assert torch.equal(b,x)
def geometry(net):
 dev=next(net.parameters()).device
 def enc(x):
  return torch.cat([net.encoder(net.encoder_transform(b.to(dev))).reshape(len(b),384) for b in x.split(8)])
 x,y=inputs()
 z=enc(x.flatten(0,2)).reshape(8,3,2,384)
 state=z.mean(1);avg=state.mean((0,1))
 ms=lambda t:t.square().sum(-1).mean()
 va=ms(z-state[:,None]);vs=ms(state-avg);vt=ms(z-avg)
 torch.testing.assert_close(vt,va+vs,rtol=2e-5,atol=1e-5)
 d=z[:,:,1]-z[:,:,0];temp=ms(d)
 with torch.no_grad():
  a=enc(y.flatten(0,1)).reshape(4,8,384)
  energy=ms(a-a.mean(1,keepdim=True))
  r=dict(app=float(va),state=float(vs),total=float(vt),fraction=float(va/vt.clamp_min(1e-12)),rank=float(rank(z.detach().cpu().numpy())),temporal=float(temp),transition_color=float(ms(d-d.mean(1,keepdim=True))),action=float(energy),tiny=bool(vt<1e-8 or energy<1e-6*vt))
  for k,c in enumerate(['default','blue','green']):r['motion_'+c]=float(ms(d[:,k]))
 return va,temp,r
def before(net,pred,losses,step,opt,obs,act):
 ps=tuple(p for p in net.encoder.parameters() if p.requires_grad)
 assert {id(p) for p in ps}=={id(p) for g in opt.param_groups for p in g['params'] if p.requires_grad}
 assert net.stop_grad and net.forward_mode=='residual' and not net.encoder.training
 def grad(l):return flat(torch.autograd.grad(l,ps,retain_graph=True))
 with preserve(net):
  va,temp,r=geometry(net)
  gv=grad(va);gt=grad(temp)
  src=net._probe_source
  out=torch.autograd.grad(losses['pred'],pred,retain_graph=True)[0].detach()
  skip=grad((src[...,:384]*out[...,:384]).sum())
  r.update(step=int(step),gV=gv.norm().item(),gT=gt.norm().item(),smooth_cos=(gv@gt/(gv.norm()*gt.norm()).clamp_min(1e-20)).item(),rms=(pred[...,:384]-src[...,:384]).detach().square().mean().sqrt().item(),batch=hashlib.sha256(act.detach().cpu().numpy().tobytes()+obs['visual'].detach().cpu().numpy().tobytes()+obs['visual_target'].detach().cpu().numpy().tobytes()).hexdigest(),rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()+(torch.cuda.get_rng_state().cpu().numpy().tobytes() if torch.cuda.is_available() else b'')).hexdigest())
  def add(k,g):
   j=g.norm();r[k+'_norm']=j.item();r[k+'_G']=(gv@g).item();r[k+'_cos']=(gv@g/(j*gv.norm()).clamp_min(1e-20)).item();r[k+'_time']=(gt@g).item()
  add('skip',skip)
  for k,l in losses.items():
   r[k]=l.item();g=grad(l);add(k,g)
   if k=='pred':
    add('std',g+skip if net.block_visual_skip else g)
    add('detached',g if net.block_visual_skip else g-skip)
  assert abs(r['std_G']-r['detached_G']-r['skip_G'])<.002*max(1,abs(r['skip_G']))
 return r,gv,flat(ps)
def after(net,record):
 r,gv,pre=record
 with torch.no_grad(),preserve(net):
  delta=flat(p for p in net.encoder.parameters() if p.requires_grad)-pre
  _,_,g=geometry(net)
  r.update(optimizer_linear=(gv@delta).item(),actual=g['app']-r['app'],update_norm=delta.norm().item(),**{'after_'+k:v for k,v in g.items()})
  assert r['update_norm']>0
 return r
