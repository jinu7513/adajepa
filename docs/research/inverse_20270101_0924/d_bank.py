from base import *
import features as ff,cache4 as lib, torch
torch.set_num_threads(1);torch.set_grad_enabled(False)
m,i=sys.argv[1],int(sys.argv[2]);assert m[0]=='D'
out=store/f'bank_{m}_{i}.npz'
assert not out.exists()
h=sha(ck(m,i));assert h==read(selection(m,i))['checkpoint_metrics']['5']['sha256']
c=ff.a.OmegaConf.load(path(m,i)/'hydra.yaml');net=ff.a.load_model(ck(m,i),c,int(c.num_action_repeat),torch.device('cpu')).eval()
tr=ff.a.hydra.utils.instantiate(c.env.dataset.transform)
y=[]
for j in range(15):
 b,_=lib.original(j)
 y.append([lib.predict(net,tr,b,b['history'][0,:,k],b['future'][:,k]) for k in range(2)])
 print(j)
pack(out,y=np.array(y),checkpoint=h)
save(out.with_suffix('.json'),dict(hash=sha(out),checkpoint=h))
