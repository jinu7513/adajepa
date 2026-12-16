from cache4 import *
import bank15 as h,torch,resource
from scripts.transition_geometry.counterfactual import tensor_obs
from omegaconf import OmegaConf
torch.set_grad_enabled(False)
assert read(F/'profile.json')['threads']==1
m=sys.argv[1];net,tr=model(m);cfg=OmegaConf.load(folder(m)/'hydra.yaml')
for j in range(int(sys.argv[2]),15,2):
 p=K/f'H5_{m}_{j}.npz'
 b=h.bank(j)
 sig=ident([sha(__file__),sha(cp(m)),sha((h.G if not j else h.five.DEST)/'bank'/f'start_{j:03}.npz'),sha(bank/f'start_{j:03}.npz')])
 if p.exists() and p.with_suffix('.json').exists() and read(p.with_suffix('.json'))['input']==sig:continue
 data={};start=time.time()
 for i in range(2):
  obs,act,tr=h.five.inputs(b,i,cfg,'cpu')
  def enc(x,s):
   return net.encode(tensor_obs(x,s,tr),torch.zeros(*x.shape[:2],10))[:,:,0,:394]
  goal=enc(b['goal'][i][None,None],b['goal_state'][None,None])[0,0]
  hist=net.encode({k:v[:1] for k,v in obs.items()},act[:1,:3])[:,:,0,:394].expand(32,-1,-1)
  y=torch.cat([enc(b['future'][a:a+4,:,i],b['states'][a:a+4,4::5]) for a in range(0,32,4)])
  z=torch.cat([hist,net.encode_act(act[:,:3])],-1);u=net.encode_act(act)
  for k in range(5):
   pred=net.predict(z[:,-3:,None])[:,-1,0,:394]
   z=torch.cat([z,torch.cat([pred,u[:,min(3+k,6)]],-1)[:,None]],1)
  if not j:
   _,out=net.rollout({k:v[:1] for k,v in obs.items()},act[:1])
   torch.testing.assert_close(out[:,:,0,:394],z[:1,:,:394],rtol=.002,atol=.002)
   _,live=net.rollout({k:v[:1,-1:] for k,v in obs.items()},act[:1,2:])
   assert live.shape[1]==6
  data['y'+str(i)]=torch.cat([hist,y],1).numpy()
  data['z'+str(i)]=z[:,:,:394].numpy();data['goal'+str(i)]=goal.numpy()
 npz(p,**data,end=b['states'][:,-1],goal_state=b['goal_state'])
 save(p.with_suffix('.json'),dict(input=sig,hash=sha(p),seconds=time.time()-start,peak_kib=resource.getrusage(0).ru_maxrss))
 print(j,flush=True)
