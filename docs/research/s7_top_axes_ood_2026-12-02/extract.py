"""CPU-only S7 evaluation on audited, matched T/noise and actual-L replays."""
from pathlib import Path
import sys,json,time,hashlib
import numpy as np,torch,hydra
from omegaconf import OmegaConf
LIVE=Path('/home/jinwoo/adajepa-two-track');sys.path.insert(0,str(LIVE))
from plan import load_model
from scripts.factorial16 import OUT,sha256
from scripts.robustness_suite.analyse import images,encode
import scripts.probe_transition_subspaces as original
R=Path(__file__).resolve().parent;CONDS=['default','redBlock','snp1','snp5','L']
def main():
 torch.set_num_threads(2);t=time.time();run=OUT/'same_window_controls/S7';cp=run/'checkpoints/model_5.pth';cfgpath=run/'hydra.yaml';digest=sha256(cp);expected='9f0608af861b76b874d0be12ef898ec67eaa0631f358e7791195b5daa2ae0449';assert digest==expected
 cfg=OmegaConf.load(cfgpath);model=load_model(cp,cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval();transform=hydra.utils.instantiate(cfg.env.dataset.transform);original.encode_trace=encode
 ldir=OUT/'robustness_suite_20261201/analysis/L_replays';protocol=json.loads((ldir/'protocol.json').read_text());hashes={};packed={};checks={}
 paths=sorted(original.REPLAYS.glob('val_*.npz'));assert len(paths)==15
 for p in paths:
  assert sha256(p)==protocol['source'][p.name];hashes[str(p)]=sha256(p);hashes[str(ldir/p.name)]=sha256(ldir/p.name)
 tr=dict(np.load(paths[0]));rgb={c:images(tr,c) for c in CONDS[:-1]};assert not np.array_equal(rgb['default'],rgb['redBlock']);assert not np.array_equal(rgb['default'],rgb['snp1']);assert not np.array_equal(rgb['snp1'],rgb['snp5']);assert np.array_equal(rgb['snp5'],images(tr,'snp5'));checks['distinct_colors_and_reproducible_noise']=True
 # Also verify no renderer operation changes stored source labels.
 states=tr['states'].copy();images(tr,'default');assert np.array_equal(states,tr['states']);checks['stored_states_unchanged']=True
 for c in CONDS:
  dest=R/f'{c}_features_private.npz'
  if dest.exists():raise RuntimeError('Refusing unverified existing partial cache: '+str(dest))
  data=original.extract(model,transform,[ldir/p.name if c=='L' else p for p in paths],c,'cpu')
  for v in data.values():
   if np.issubdtype(v.dtype,np.number):assert np.isfinite(v).all()
  assert len(data['z'])==270 and len(np.unique(data['episode']))==15
  np.savez_compressed(dest,**data);packed[c]=data;print('CONDITION COMPLETE',c,round(time.time()-t,1),flush=True)
 for c in CONDS[1:-1]:
  for k in ['physical_state','physical_delta','actions','episode','transition','contact']:np.testing.assert_array_equal(packed[c][k],packed['default'][k])
 for k in ['episode','transition','actions']:np.testing.assert_array_equal(packed['L'][k],packed['default'][k])
 assert not np.array_equal(packed['L']['physical_state'],packed['default']['physical_state']);checks['matched_T_labels_real_L_labels']=True;assert sha256(cp)==digest
 for p in [Path(__file__),LIVE/'scripts/robustness_suite/analyse.py',LIVE/'scripts/probe_transition_subspaces.py',LIVE/'scripts/transition_geometry/remeasure.py',LIVE/'planning/image_corruption.py',ldir/'protocol.json']:hashes[str(p)]=sha256(p)
 (R/'extraction_manifest.json').write_text(json.dumps(dict(checkpoint=str(cp),checkpoint_sha256=digest,config=str(cfgpath),config_sha256=sha256(cfgpath),sources=hashes,device='cpu',threads=2,elapsed_seconds=time.time()-t,checks=checks,conditions=CONDS,features={c:{'path':str(R/f'{c}_features_private.npz'),'sha256':sha256(R/f'{c}_features_private.npz'),'evaluation_pairs':np.c_[v['episode'],v['transition']].tolist()} for c,v in packed.items()}),indent=2));print('ALL COMPLETE',round(time.time()-t,1),flush=True)
if __name__=='__main__':main()
