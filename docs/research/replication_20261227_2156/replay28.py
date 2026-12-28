"""Replay anchors and the whole panel with the original CPU H1 inference path."""
from gate27 import *
import torch,features as f,multiprocessing as mp
from scripts.transition_geometry.counterfactual import tensor_obs
root=O/'ref28'
torch.set_num_threads(1);torch.set_grad_enabled(False)
def load(m,i):
 cfg=f.a.OmegaConf.load(path(m,i)/'hydra.yaml')
 ck=path(m,i)/'checkpoints/model_5.pth'
 net=f.a.load_model(ck,cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval()
 assert {x.dtype for x in net.parameters()}=={torch.float32}
 assert not torch.is_autocast_enabled() and not torch.is_autocast_cpu_enabled()
 return net,f.a.hydra.utils.instantiate(cfg.env.dataset.transform)
def actions(b):
 raw=np.concatenate([np.broadcast_to(b['history_actions'],(32,2,10)),b['actions'].reshape(32,1,10)],1)
 return ((torch.tensor(raw,dtype=torch.float32).reshape(32,-1,2)-f.a.ACTION_MEAN)/f.a.ACTION_STD).reshape(32,3,10)
def replay(net,tr,b,q,c,bs=32):
 def enc(x,s,a):return net.encode(tensor_obs(x,s,tr),a)[:,:,0,:394]
 act=actions(b)
 x=enc(q['h'][None,:,c],b['history_states'][:1],act[:1]).expand(32,-1,-1)
 pred=net.predict(torch.cat([x,net.encode_act(act)],-1)[:,:,None])[:,-1,0,:394]
 y=torch.cat([enc(q['f'][j:j+bs,c,None],b['end'][j:j+bs,None],torch.zeros(bs,1,10))[:,0] for j in range(0,32,bs)])
 goal=enc(q['goal'][c][None,None],b['goal_state'][None,None],torch.zeros(1,1,10))[0,0]
 return torch.stack([y,pred]).numpy(),goal.numpy(),x[:,2].numpy()
def run(j):
 b=d.base(j);scene=H/f'scene{j}.npz';q=dict(np.load(scene))
 assert sha(scene)==read(scene.with_suffix('.json'))['hash']
 for a,v in [(q['h'][:,:2],b['history'][0]),(q['f'][:,:2],b['future']),(q['goal'][:2],b['goal_image'])]:assert np.array_equal(a,v)
 for m in ['C4','C5']:
  out=root/f'panel_{m}_0_{j}.npz';ref=np.load(Z/f'{m}_0.npz');ys=[];gs=[];net,tr=models[m]
  for c in [0,1,2,7,8,*range(9,25)]:
   y,g,x=replay(net,tr,b,q,c)
   if c<2:
    err=[float(abs(a-v).max()) for a,v in [(x,ref[f'1_{j}_{c}'][0]),(y,ref[f'1_{j}_{c}'][1:]),(g,ref[f'goal{j}_{c}'][0])]]
    print(m,j,c,err,flush=True)
    assert max(err)<=.002
   ys.append(y);gs.append(g)
  pack(out,y=np.array(ys),g=np.array(gs))
  save(out.with_suffix('.json'),dict(hash=sha(out),scene=sha(scene),checkpoint=hashes[m],code=sha(__file__),device='cpu',batch=32))
 return j
if __name__=='__main__':
 lockplan()
 hashes={m:sha(path(m)/'checkpoints/model_5.pth') for m in ['C4','C5']}
 for m in hashes:assert hashes[m]==read(Z/f'{m}_0.json')['checkpoint']
 models={m:load(m,0) for m in hashes}
 with mp.get_context('fork').Pool(15) as pool:print(pool.map(run,range(15)))
