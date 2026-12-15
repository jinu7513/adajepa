from local15 import *
import torch,hydra,copy,fcntl
from omegaconf import OmegaConf
from datasets.pusht_dset import ColorPairPushTDataset as Data,VideoReader
from datasets.img_transforms import default_transform
from models.observed_delta_inverse import ObservedDeltaInverse
from models.sigreg import sigreg
from utils import seed
torch.set_num_threads(1)
assert not torch.cuda.is_available()
lock=open(V/'gradient.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
cfg=OmegaConf.load(folder('S7')/'hydra.yaml')
src=Path(cfg.training.initial_checkpoint);assert sha(src)==read(N/'resolved.json')['fits']['S6']['row']['initialization_sha256']
colors=['default','blue','green']
tr=default_transform()
data=Data(color_domains=colors,color_pair_mode='same_window_random',data_path=cfg.env.dataset.data_path+'/train',transform=tr)
data.set_epoch(1)
counts=np.array(data.seq_lengths)-19;starts=np.cumsum(counts)-counts
def index(n):
 a=np.searchsorted(starts,n,side='right')-1
 return int(a),int(n-starts[a])
order=np.random.RandomState(0).permutation(sum(counts))
assert len(order)==1981721
def im(a,t,c):
 v=VideoReader(str(data._paired_path(a,c)),num_threads=1).get_batch(range(t,t+20,5))
 return tr(v.permute(0,3,1,2)/255.)
def obs(n):
 a,t=index(n);frames=range(t,t+20,5)
 return torch.stack([im(a,t,c) for c in colors]),data.proprios[a,frames],data.actions[a,t:t+20].reshape(4,10),data.states[a,t],a,t
def batch(t):
 f=V/f'batch{t}.pt'
 if not f.exists():
  x=torch.utils.data.default_collate([obs(n) for n in order[t*32:(t+1)*32]])
  tmp=f.with_suffix('.tmp');torch.save(x,tmp);tmp.replace(f)
 return torch.load(f,weights_only=True)
probe=torch.stack([obs(k)[0][:,1:3] for k in order[-8:]])
def geometry(net):
 z=net.encoder(net.encoder_transform(probe.flatten(0,2))).reshape(8,3,2,384)
 v=(z-z.mean(1,keepdim=True)).square().sum(-1).mean()
 h=z.detach().double().numpy()
 between=sq(ctr(h.mean(1).reshape(-1,384))).mean()
 delta=h[:,:,1]-h[:,:,0]
 return v,dict(physical=between,total=between+v.item(),rank=rank(h),transition=sq(delta-delta.mean(1,keepdims=True)).mean(),pair_transition=2*sq(delta-delta.mean(1,keepdims=True)).mean()*1.5)
def make(m):
 seed(0);ck=torch.load(src,map_location='cpu',weights_only=False)
 parts={k:ck[k] for k in ('encoder','action_encoder','proprio_encoder','predictor')}
 for p in parts.values():p.requires_grad_(True)
 net=hydra.utils.instantiate(cfg.model,**parts,decoder=None,proprio_dim=10,action_dim=10,concat_dim=1,num_action_repeat=1,num_proprio_repeat=1,stop_grad=True,encoder_eval_mode=True,forward_mode='residual' if int(m[1])&1 else 'direct')
 with torch.random.fork_rng(devices=[]):
  torch.manual_seed(0);inv=ObservedDeltaInverse()
 net.train();assert not net.encoder.training
 opts=[torch.optim.Adam(net.encoder.parameters(),lr=1e-5),torch.optim.AdamW(net.predictor.parameters(),lr=.0005),torch.optim.AdamW(itertools.chain(net.action_encoder.parameters(),net.proprio_encoder.parameters()),lr=.0005)]
 if int(m[1])&2:opts.append(torch.optim.AdamW(inv.parameters(),lr=.0005))
 return net,inv,opts
def step(m,t,net,inv,opts,log):
 x,h,u,s,a,b=batch(t);data.color_pair_mode='same_window_random' if m[0]=='S' else 'cross_window_random'
 pairs=[data.pair_for(i,j) for i,j in zip(a,b)]
 assert all((i==j)==(m[0]=='S') for i,j in pairs)
 o=dict(visual=x[range(32),[colors.index(i) for i,j in pairs]],visual_target=x[range(32),[colors.index(j) for i,j in pairs]],proprio=h)
 for opt in opts:opt.zero_grad()
 pred,_,_,loss,comp=net(o,u)
 z=net.encode_obs(o)['visual']
 unique,indices=torch.unique(s,dim=0,return_inverse=True)
 chosen=torch.full((len(unique),),len(s)).scatter_reduce_(0,indices,torch.arange(len(s)),reduce='amin')
 losses=dict(pred=loss,sig=.01*sigreg(z[chosen],generator=torch.Generator().manual_seed(t)))
 if int(m[1])&2:losses['inv']=.1*inv(z,u)
 if log:
  ps=list(net.encoder.parameters())
  flat=lambda xs:torch.cat([x.detach().reshape(-1) for x in xs])
  grad=lambda l:flat(torch.autograd.grad(l,ps,retain_graph=True))
  v,r=geometry(net);gv=grad(v);pre=flat(ps)
  delta=pred.detach()[...,:384]-z[:,:3].detach()
  r.update(model=m,step=t,app=v.item(),gV=gv.norm().item(),output=delta.square().sum(-1).mean().sqrt().item(),raw_predictor=(delta if net.forward_mode=='residual' else pred.detach()[...,:384]).square().sum(-1).mean().sqrt().item(),samples=ident(list(map(int,order[t*32:t*32+32]))),pairs=ident(pairs))
  for k,l in losses.items():
   g=grad(l);dot=gv.dot(g);r[k]=l.item();r[k+'_norm']=g.norm().item();r[k+'_G']=dot.item();r[k+'_cos']=(dot/(gv.norm()*g.norm()).clamp_min(1e-20)).item()
  r['sum_G']=sum(r[k+'_G'] for k in losses);r['sgd_first_order']=-1e-5*r['sum_G']
 sum(losses.values()).backward()
 if log:np.testing.assert_allclose(gv.dot(flat(p.grad for p in ps)).item(),r['sum_G'],rtol=.001,atol=1e-4)
 for opt in opts:opt.step()
 if log:
  with torch.no_grad():
   du=flat(ps)-pre;post,_=geometry(net)
   r.update(adam_linear=gv.dot(du).item(),update_norm=du.norm().item(),app_after=post.item(),actual=post.item()-r['app'])
  return r
marks=[0,10,25,50,100,300,500,1000,3000]
limit=int(sys.argv[1]) if len(sys.argv)>1 else 10
assert limit in marks
models='S6 C6 S7 C7 S4 C4 S5 C5'.split()
save('pilot.json',dict(marks=marks,limit=limit,models=models,checkpoint=sha(src),seed=0,batch=32,probe=[index(n) for n in order[-8:]],first=[index(n) for n in order[:32]]))
for end in [n for n in marks if n<=limit]:
 for m in models:
  start=time.time();p=V/f'{m}.pt'
  if p.exists() and read(V/f'{m}.json')['end']>=end:continue
  net,inv,opts=make(m);begin=0
  if p.exists():
   ck=torch.load(p,map_location='cpu',weights_only=False)
   net.load_state_dict(ck['net']);inv.load_state_dict(ck['inv'])
   for o,q in zip(opts,ck['opt']):o.load_state_dict(q)
   torch.set_rng_state(ck['rng']);begin=ck['end']+1;del ck
  for t in range(begin,end+1):r=step(m,t,net,inv,opts,t==end)
  tmp=p.with_suffix('.tmp')
  torch.save(dict(net=net.state_dict(),inv=inv.state_dict(),opt=[o.state_dict() for o in opts],rng=torch.get_rng_state(),end=end),tmp);tmp.replace(p)
  save(Y/'steps'/f'{m}_{end:04}.json',r);save(V/f'{m}.json',dict(end=end))
  write('gradient.csv',[read(f) for f in sorted((Y/'steps').glob('*.json'))])
  print(m,end,r['pred_G'],r['adam_linear'],r['actual'],time.time()-start,flush=True)
  del net,inv,opts
