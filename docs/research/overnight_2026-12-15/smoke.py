from pair15 import *
import torch
from datasets.pusht_dset import ColorPairPushTDataset
from datasets.img_transforms import default_transform
from datasets.traj_dset import TrajSlicerDataset
from scripts.robustness_suite.analyse import load_model,OmegaConf
torch.set_grad_enabled(False)
cfg=OmegaConf.load(folder('S7')/'hydra.yaml')
d=ColorPairPushTDataset(color_domains=C,color_pair_mode='same_window_random',data_path=cfg.env.dataset.data_path+'/train',n_rollout=4,transform=default_transform())
np.random.seed(0);ds=TrajSlicerDataset(d,4,5);d.set_epoch(2)
model=load_model(cp('S7'),cfg,1,torch.device('cpu')).eval()
out=[]
for p in sorted(levels.values()):
 patch(p);o,u,s=next(iter(torch.utils.data.DataLoader(ds,batch_size=4)))
 pred,_,_,loss,comp=model(o,u)
 tgt=model.encode(dict(visual=o['visual_target'],proprio=o['proprio']),u)[:,1:]
 torch.testing.assert_close(loss,((pred[...,:394]-tgt[...,:394])**2).mean())
 if not p:baseline=pred.clone()
 torch.testing.assert_close(pred,baseline)
 out.append(dict(p=p,loss=float(loss),pairs=[d.pair_for(a,b) for a,b,e in ds.slices[:4]]))
assert out[0]['loss']!=out[-1]['loss']
save('smoke.json',dict(results=out,source=sha(L/'models/visual_world_model.py'),passed=True))
