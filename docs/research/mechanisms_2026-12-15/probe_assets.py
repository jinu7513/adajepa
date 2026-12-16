from local15 import *
import torch
from datasets.pusht_dset import VideoReader
from datasets.img_transforms import default_transform
from scripts.transition_geometry.counterfactual import branch
from scripts.robustness_suite.analyse import REPLAYS
from omegaconf import OmegaConf
cfg=OmegaConf.load(folder('S7')/'hydra.yaml')
tr=default_transform()
def im(i,t,c):
 p=Path(cfg.env.dataset.data_path)/'train/colors'/c/'obses'/f'episode_{i:03}.mp4'
 return tr(VideoReader(str(p),num_threads=1).get_batch([t+5,t+10]).permute(0,3,1,2)/255.)
ids=read('pilot.json')['probe']
images=torch.stack([torch.stack([im(i,t,c) for c in ['default','blue','green']]) for i,t in ids])
paths=sorted(REPLAYS.glob('train_*.npz'))[:8]
a=[dict(np.load(p)) for p in paths];out=[]
for j,trace in enumerate(a[:4]):
 t=35
 b=[branch(trace,t,v['actions'][t:t+5],152+j) for v in a]
 assert all(np.array_equal(v['full_start'],b[0]['full_start']) for v in b)
 out.append(tr(torch.tensor(np.stack([v['future'][0] for v in b])).permute(0,3,1,2)/255.))
torch.save((images,torch.stack(out)),V/'probe.pt')
save('probe.json',dict(sha=sha(V/'probe.pt'),shape=list(images.shape),ids=ids,branches={str(p):sha(p) for p in paths},control=t))
