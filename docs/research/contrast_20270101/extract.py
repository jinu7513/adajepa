from core02 import *
import scenes as sc,cache4 as lib,features as ff,torch
from scripts.transition_geometry.counterfactual import tensor_obs
torch.set_grad_enabled(False);torch.set_num_threads(1)
m,i=sys.argv[1],int(sys.argv[2])
c=ff.a.OmegaConf.load(path(m,i)/'hydra.yaml')
h=refs[m,i,'redBlock']['checkpoint'];assert sha(cp(m,i))==h
net=ff.a.load_model(cp(m,i),c,int(c.num_action_repeat),torch.device('cpu')).eval()
tr=ff.a.hydra.utils.instantiate(c.env.dataset.transform)
states=np.load(W/'attenuation_0707/states.npy')[:192]
train=[]
for x in np.load(cache02/'train.npy',mmap_mode='r').transpose(1,0,2,3,4):
 train.append(torch.cat([net.encode(tensor_obs(q[:,None].copy(),s[:,None],tr),torch.zeros(len(q),1,10))[:,0,0,:384] for q,s in zip(np.array_split(x,24),np.array_split(states,24))]).numpy())
 print(len(train),flush=True)
ys=[]
for j in range(15):
 b,_=lib.original(j);r=np.load(cache02/f'red{j}.npz');a=np.load(temp/f'bank{j}.npz')
 ys.append([np.array(lib.predict(net,tr,b,x,y))[...,:384] for x,y in [(r['h'],r['y'])]+[(a['h'][:,l],a['y'][:,l]) for l in range(2)]])
 print(j,flush=True)
pack(cache02/f'{m}_{i}.npz',train=np.stack(train),y=np.stack(ys),checkpoint=h)
