"""Validation-trajectory bootstrap, conditional on fixed train-fitted probe."""
import json,csv
from pathlib import Path
import numpy as np,torch
from omegaconf import OmegaConf
import p2
from p1 import ROOT,OUT,MODELS,save
from p2 import probe,partition

def grouped_ci(v,ep):
 ep=np.asarray(ep);v=np.asarray(v);uniq=np.unique(ep);sums=np.array([v[ep==u].sum(0) for u in uniq]);ns=np.array([(ep==u).sum() for u in uniq]);ix=np.random.default_rng(20261211).integers(len(uniq),size=(3000,len(uniq)));boot=sums[ix].sum(1)/ns[ix].sum(1)
 return dict(independent_trajectories=len(uniq),mean=float(v.mean()),low=float(np.quantile(boot,.025)),high=float(np.quantile(boot,.975)))
def main():
 p2.KS=['full'];manifest=json.loads((ROOT/'P2_manifest.json').read_text());data=Path(OmegaConf.load(OUT/'C0/hydra.yaml').env.dataset.data_path);states={s:torch.load(data/s/'states.pth',weights_only=False).numpy() for s in ['train','val']};errors={};rows=[];parts=[]
 for m in MODELS:
  a=dict(np.load(manifest['sources'][m]['path']));y={}
  for s in states:
   pairs=a[f'{s}_default_pairs'];t=states[s][pairs[:,0],pairs[:,1]+10];y[s]=np.c_[t[:,2:4],np.sin(t[:,4]),np.cos(t[:,4]),t[:,:2]].astype(float)
  z=a['train_default_z'].astype(float);v={c:a[f'val_{c}_z'].astype(float) for c in ['default','redBlock']};pr,_=probe(z,z,y['train'],a['train_default_pairs'][:,0],v);eps=a['val_default_pairs'][:,0];errors[m]={}
  for c,pred in pr['full'][0].items():
   errors[m][c]={}
   for group,sl in [('block_xy',slice(0,2)),('agent_xy',slice(4,6))]:
    se=np.square(pred[:,sl]-y['val'][:,sl]).sum(1);errors[m][c][group]=se;rows.append(dict(model=m,color=c,target=group,metric='Euclidean squared error px2',**grouped_ci(se,eps)))
  x=np.stack([a['val_default_z'],a['val_redBlock_z']]).astype(float);uniq=np.unique(eps);rng=np.random.default_rng(20261211);bs=[]
  for _ in range(1000):
   selected=rng.choice(uniq,len(uniq),replace=True);ii=np.concatenate([np.flatnonzero(eps==u) for u in selected]);bs.append(partition(x[:,ii]))
  point=partition(x)
  for k in ['color_mean_fraction','state_mean_fraction','interaction_fraction']:
   vals=[b[k] for b in bs];parts.append(dict(model=m,metric=k,mean=point[k],low=float(np.quantile(vals,.025)),high=float(np.quantile(vals,.975)),independent_trajectories=len(uniq)))
 contrasts=[]
 for other in ['C0','C5','C6','D7','S7']:
  for group in ['block_xy','agent_xy']:
   contrasts.append(dict(contrast='C7 minus '+other,color='redBlock',metric=group+' squared error px2',**grouped_ci(errors['C7']['redBlock'][group]-errors[other]['redBlock'][group],eps)))
 save(ROOT/'P2_uncertainty.json',dict(note='Fixed trained encoder and train-fitted full384D probe; validation-trajectory cluster bootstrap only, not training-seed or probe-training uncertainty.1000 partition,3000 error draws,seed20261211. Physical CI units squaredEuclidean px2; sqrt point mean yields Euclidean RMSE.',probes=rows,variance_partition=parts,paired_contrasts=contrasts))
 print('P2 uncertainty complete')
if __name__=='__main__':main()
