from design import *
import copy,torch,instrument as obs,textwrap
from identity import vec,dot,norm
from scripts.transition_geometry.counterfactual import tensor_obs
def probe(net):
 x=obs.probe()[:,:3].transpose(1,2)
 z=net.encoder(net.encoder_transform(x.flatten(0,2))).reshape(8,3,3,384).double()
 u=z.mean(1)
 return [(z-u[:,None]).square().sum(-1).mean(),(u-u.mean((0,1))).square().sum(-1).mean()]
def targets():
 return [(m,s) for m,i,s in cases() if i==0 and m in conditions and s in [0,100,300,1000,3000,61929,309645] and (s!=0 or m=='C7') and not ('late' in m and s<=300)]
def run(tag,step):
 target=work/f'grad_{tag}_{step}.json'
 if target.exists():return
 g=obs.prior();torch.set_num_threads(1)
 base,head,optim=g['make']('C7')
 file=loc(tag,0,step)
 ck=torch.load(file,map_location='cpu',weights_only=False)
 if 'net' not in ck:
  names=['encoder_optimizer','predictor_optimizer','action_encoder_optimizer','factorial_inverse_optimizer']
  assert ck['optimizer_steps']==step and all(k in ck for k in names+['factorial_inverse_head'])
  for k in ['encoder','action_encoder','proprio_encoder','predictor']:getattr(base,k).load_state_dict(ck[k].state_dict())
  head.load_state_dict(ck['factorial_inverse_head'].state_dict());states=[ck[k] for k in names]
 else:
  assert ck['step']==step and read(file.with_suffix('.json'))['archive']==sha(file)
  base.load_state_dict(ck['net']);head.load_state_dict(ck['inv']);states=ck['opt']
 assert len(states)==4
 for op,state in zip(optim,states):
  op.load_state_dict(copy.deepcopy(state))
  assert all(int(o['step'])==step for o in op.state.values())
 del ck
 params=list(base.encoder.parameters());pv=probe(base)
 pg=[vec(torch.autograd.grad(v,params,retain_graph=True)).detach() for v in pv]
 vals=[float(v.detach()) for v in pv];vals.append(sum(vals));pg.append(pg[0]+pg[1])
 # Fixed block decoder, 32 TRAIN parents fit and 16 disjoint TRAIN parents scored.
 root0=W/'attenuation_0707';frames=np.load(root0/'frames.npy',mmap_mode='r')[:192:4,0];bs=np.load(root0/'states.npy')[:192:4]
 images=tensor_obs(frames[:,None],bs[:,None],g['tr'])['visual'][:,0]
 def enc(net,x):return torch.cat([net.encoder(net.encoder_transform(t)).reshape(len(t),384) for t in x.split(8)]).double().numpy()
 with torch.no_grad():z=enc(base,images)
 y=bs[:,:][...,2:4];u=z[:32].mean(0);v=y[:32].mean(0);a=z[:32]-u;gram=a@a.T
 coef=a.T@np.linalg.solve(gram+.1*gram.trace()/32*np.eye(32),y[:32]-v)
 rmse=lambda a:float(np.sqrt(np.mean(((a-u)@coef+v-y[32:])**2)))
 before=rmse(z[32:]);result=[];proj=[]
 lossfn=textwrap.dedent((U/'adam3.py').read_text().split('   key=regime+skip\n')[1].split('   if skip==')[0]).replace('0 if label=="source" else 11','step')
 for kind,j in [('balanced',0),('native_pairs',0)]:
  x,h,u0,s,ep,ts=g['batch'](j);ds=g['data'];cs=g['colors'];n=32 if kind=='native_pairs' else 4
  assert not set(map(int,ep[:n])).intersection(int(np.load(t)['episode']) for t in sorted((B/'C7/contact_diagnostics/replays').glob('train_*.npz'))[32:])
  for regime in 'SC':
   ds.color_pair_mode='same_window_random' if regime=='S' else 'cross_window_random'
   pairs=[ds.pair_for(i,t) for i,t in zip(ep,ts)]
   meta=dict(model=tag,step=step,kind=kind,regime=regime,batch=j,n=n,encoder_lr=optim[0].param_groups[0]['lr'])
   for skip in ['ON','SG']:
    net,inv,opts=copy.deepcopy((base,head,optim))
    for op in opts:op.zero_grad()
    ctx=dict(**locals());ctx.update(torch=torch,u=u0)
    exec(lossfn,ctx)
    pred=ctx['pred'];loss=ctx['loss']+ctx['aux'];loss.backward()
    grad=vec([q.grad for q in net.encoder.parameters()]).detach()
    pp=vec([q.grad for q in net.predictor.parameters() if q.grad is not None]).detach()
    if skip=='ON':old=pred.detach().clone();oldpg=pp.clone();on=grad.clone()
    else:
     assert torch.equal(pred,old) and torch.equal(oldpg,pp)
     delta=on-grad;mag=norm(delta);whole=norm(on)
     for label,den,t in zip(['app','state','total'],vals,pg):
      d=dot(t,delta);gn=norm(t)
      proj.append(dict(**meta,quantity=label,value=den,dot=d,grad_norm=gn,skip_norm=mag,total_norm=whole,skip_ratio=mag/whole if whole>1e-10 else None,cos=d/(gn*mag) if min(gn,mag)>1e-10 else None,projection=d/den if den>1e-10 else None))
    for op in opts:op.step()
    with torch.no_grad():
     after=[float(t) for t in probe(net)];post=rmse(enc(net,images[32:]))
     result.append(dict(**meta,skip=skip,app=vals[0],state=vals[1],F=vals[0]/vals[2],app_after=after[0],state_after=after[1],app_relative=after[0]/vals[0]-1,state_relative=after[1]/vals[1]-1,F_change=after[0]/sum(after)-vals[0]/vals[2],block_before=before,block_after=post,block_change=post-before))
    del ctx,net,inv,opts,loss,pred
 save(target,dict(source=sha(file),projections=proj,updates=result))
if __name__=='__main__':
 if len(sys.argv)==1:
  for m,t in targets():
   if not (work/f"grad_{m}_{t}.json").exists():print(m,t)
 else:run(sys.argv[1],int(sys.argv[2]))
