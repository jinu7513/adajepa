from pathlib import Path
import json,hashlib,numpy as np,time
R=Path('/home/jinwoo/adajepa-point-maze');D=Path('/home/jinwoo/adajepa-experiments/data_full/point_maze_medium');Q=Path(__file__).resolve().parent
meta=json.loads((D/'manifest.json').read_text());tr=set(meta['train_episodes']);va=set(meta['val_episodes']);assert len(tr)==3600 and len(va)==400 and not tr&va and tr|va==set(range(4000));n=0
for ep in range(4000):
 for c in ['default','blue','green']+(['redBlock'] if ep in va else []):
  p=D/'colors'/c/f'episode_{ep:04d}.npy';a=np.load(p,mmap_mode='r');assert a.shape==(100,224,224,3) and a.dtype==np.uint8;n+=1
assert n==12400
prior=json.loads((R/'preparation/source_hashes.json').read_text());checks={}
for f in ['train.py','datasets/medium_color.py','conf/env/medium_color.yaml','env/pointmaze/point_maze_wrapper.py']:
 actual=hashlib.sha256((R/f).read_bytes()).hexdigest();assert actual==prior[f];checks[f]=actual
(Q/'medium_readiness.json').write_text(json.dumps({'state':'passed','arrays_verified':n,'train_trajectories':3600,'validation_trajectories':400,'source_hashes':checks,'timestamp':time.time()},indent=2));print('READY',n)
