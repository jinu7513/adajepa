from env5 import *
check()
sys.path.insert(0,str(F))
import cache4 as lib,features as f,torch
from scripts.transition_geometry.counterfactual import tensor_obs
torch.set_grad_enabled(False);torch.set_num_threads(1)
def panel(m,i):
 d=directory(m,i);ck=d/'checkpoints/model_5.pth'
 if not ck.exists():return
 h=sha(ck)
 if (d/'selection.json').exists():assert h==read(d/'selection.json')['checkpoint_metrics']['5']['sha256']
 cfg=f.a.OmegaConf.load(d/'hydra.yaml')
 net=None
 for j in range(15):
  p=H/f'scene{j}.npz'
  for _ in range(900):
   if p.with_suffix('.json').exists():break
   time.sleep(2)
  z=read(p.with_suffix('.json'));assert z['hash']==sha(p)
  out=H/f'panel_{m}_{i}_{j}.npz'
  sig=ident([sha(__file__),h,z['hash'],sha(F/'cache4.py')])
  if out.exists() and out.with_suffix('.json').exists() and read(out.with_suffix('.json'))['sig']==sig and read(out.with_suffix('.json'))['hash']==sha(out):continue
  if net is None:
   net=f.a.load_model(ck,cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval()
   tr=f.a.hydra.utils.instantiate(cfg.env.dataset.transform)
  b,_=lib.original(j);q=dict(np.load(p));ys=[];gs=[]
  for c in [0,1,2,7,8,*range(9,25)]:
   y,pred=lib.predict(net,tr,b,q['h'][:,c],q['f'][:,c])
   goal=net.encode(tensor_obs(q['goal'][c][None,None],b['goal_state'][None,None],tr),torch.zeros(1,1,10))[0,0,0,:394].numpy()
   ys.append([y,pred]);gs.append(goal)
  pack(out,y=np.array(ys),g=np.array(gs))
  save(out.with_suffix('.json'),dict(sig=sig,hash=sha(out),checkpoint=h,scene=z['hash']))
  print(m,i,j)
if __name__=='__main__':
 for m,i in [(m,i) for i in range(3) for m in ['S7','C7','D7']]+[(m,0) for m in ['C7-SG','S7-SG','S6','C6','D6','P50']]+[(m,i) for i in [1,2] for m in ['C6','S6','D6']]:
  if int(sys.argv[1])==['S7','C7','D7','C7-SG','S7-SG','S6','C6','D6','P50'].index(m)%3:panel(m,i)
