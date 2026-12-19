from env5 import *
check()
sys.path.insert(0,str(F))
import features as f,cache4 as lib,torch
from scripts.transition_geometry.counterfactual import tensor_obs
torch.set_grad_enabled(False)
for m in ['S7','C7','D7','C7-SG','C4','C5','C6','D4','D5','D6','S6','S7-SG']:
 d=directory(m,0);p=d/'checkpoints/model_5.pth'
 if not p.exists():continue
 h=sha(p);out=H/f'physical_{m}.npz'
 if out.exists() and out.with_suffix('.json').exists() and read(out.with_suffix('.json'))['checkpoint']==h:continue
 cfg=f.a.OmegaConf.load(d/'hydra.yaml');net=f.a.load_model(p,cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval()
 tr=f.a.hydra.utils.instantiate(cfg.env.dataset.transform)
 a=[]
 for j in range(15):
  b,_=lib.original(j);scene=H/f'scene{j}.npz'
  assert sha(scene)==read(scene.with_suffix('.json'))['hash']
  with np.load(scene) as z:images=z['h'][-1,:3];hist=z['h'];future=z['f']
  x=net.encode(tensor_obs(images[:,None],np.repeat(b['history_states'][:1,-1:],3,axis=0),tr),torch.zeros(3,1,10))[:,0,0,:384].numpy()
  colors=[]
  for c in range(3):
   ref=H/f'panel_{m}_0_{j}.npz'
   if ref.with_suffix('.json').exists():
    with np.load(ref) as z:y,pred=z['y'][c]
   elif m in ['S7','C7','D7']:
    with np.load(K/f'{m}_{j}.npz') as z:y,pred=z['z'][c]
   else:y,pred=lib.predict(net,tr,b,hist[:,c],future[:,c])
   colors.append(np.stack([np.tile(x[c],(32,1)),y[:,:384],pred[:,:384]]))
  a.append(colors)
 pack(out,z=np.array(a));save(out.with_suffix('.json'),dict(checkpoint=h,hash=sha(out)));print(m)
