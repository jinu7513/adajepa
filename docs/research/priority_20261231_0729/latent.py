from design import *
import torch,features as ff,instrument as obs,cache4 as lib
from scripts.transition_geometry.counterfactual import tensor_obs
torch.set_num_threads(1);torch.set_grad_enabled(False)
def run(m,i,s):
 assert not torch.cuda.is_available()
 file=loc(m,i,s);h=sha(file);dest=dst(m,i,s)
 if dest.exists():assert str(np.load(dest)['hash'])==h;return
 d=path(m,i);cfg=ff.a.OmegaConf.load(d/'hydra.yaml')
 net=ff.a.load_model(file if s>=61929 else loc(m[:2],0,309645),cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval()
 if s<61929:
  assert read(file.with_suffix('.json'))['archive']==h
  ck=torch.load(file,map_location='cpu',weights_only=False);assert ck['step']==s
  net.load_state_dict(ck['net']);del ck
 assert net.forward_mode==('direct' if m.endswith('6') else 'residual')
 tr=ff.a.hydra.utils.instantiate(cfg.env.dataset.transform)
 def encode(x):
  return torch.cat([net.encode(tensor_obs(y[:,None],np.zeros((len(y),1,7)),tr),torch.zeros(len(y),1,10))[:,0,0,:384] for y in np.array_split(x,np.arange(8,len(x),8))]).numpy()
 extra={};summary=obs.measure(net)
 if s==309645:
  root0=W/'attenuation_0707'
  frames=np.load(root0/'frames.npy',mmap_mode='r')
  train=np.stack([encode(frames[:,k]) for k in range(2)])
  extra['train']=train[:,:192];extra['current']=train[:,192:]
  extra['train_states']=np.load(root0/'states.npy')[:192]
 endpoints=[];used=[]
 for j in range(15):
  b=bankdata(j);old=panel(m,i,j) if s==309645 else None
  if old:
   f,t=old;assert t['checkpoint']==h
   y=np.load(f)['y'][:2,:,:,:384];used.append(str(f))
  else:
   y=np.array([lib.predict(net,tr,b,b['history'][0,:,c],b['future'][:,c]) for c in [0,1]])[...,:384]
  endpoints.append(y)
 z=np.array(endpoints)
 assert z.shape==(15,2,2,32,384) and np.isfinite(z).all()
 pack(dest,y=z,hash=h,**extra)
 save(dest.with_suffix('.json'),dict(model=m,seed=i,step=s,file=file,hash=h,cache=sha(dest),reused=len(used),**summary))
 print(stamp(),m,i,s,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
