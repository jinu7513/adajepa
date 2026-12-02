"""Minimal CPU extraction of missing common-cohort state features; frozen encoder only."""
import sys,json,hashlib,gc
from pathlib import Path
import numpy as np,torch,hydra
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'training_geometry_20261202'))
from analyze import plans,Windows
from scripts.factorial16 import OUT,sha256
from datasets.pusht_dset import FixedColorPushTDataset
from plan import load_model
R=Path(__file__).resolve().parent
(R/'features').mkdir(exist_ok=True)
torch.set_num_threads(2)
eval_cfg=OmegaConf.load(OUT/'C0/hydra.yaml')
ds=FixedColorPushTDataset(data_path=str(Path(eval_cfg.env.dataset.data_path)/'train'),color_domain='default',transform=hydra.utils.instantiate(eval_cfg.env.dataset.transform))
items=plans(ds,256,20261204)
ref=np.load(R.parent/'mechanism_analysis_20261202_v1/features/C6.npz')['train_default_pairs']
assert np.array_equal(items,ref)
manifest={}
for name in ['C4','D6']:
 dest=R/'features'/f'{name}.npz';cp=OUT/name/'checkpoints/model_5.pth';cfgp=OUT/name/'hydra.yaml';digest=sha256(cp)
 assert digest==json.loads((OUT/name/'selection.json').read_text())['checkpoint_metrics']['5']['sha256']
 if not dest.exists():
  cfg=OmegaConf.load(cfgp);model=load_model(cp,cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval();z=[]
  with torch.no_grad():
   for obs,actions,states in DataLoader(Windows(ds,items),batch_size=16,num_workers=2):
    enc=model.encode_obs({k:v[:,2:3] for k,v in obs.items()})
    v=enc['visual'];assert v.shape[2:]==(1,384)
    z.append(v[:,0].mean(1).cpu().numpy())
  np.savez_compressed(dest,train_default_z=np.concatenate(z),train_default_pairs=items)
  del model;gc.collect()
 assert sha256(cp)==digest
 manifest[name]={'path':str(dest),'sha256':sha256(dest),'checkpoint':str(cp),'checkpoint_sha256':digest,'config_sha256':sha256(cfgp),'device':'cpu','n':256,'seed':20261204,'selection':'last history frame, start+10, default; native one visual token'}
 print(name,'complete',flush=True)
(R/'missing_features_manifest.json').write_text(json.dumps(manifest,indent=2))
