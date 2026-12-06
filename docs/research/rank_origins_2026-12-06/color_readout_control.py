import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='2'
from analyze import P,MED,ridge,write,sha
import json,numpy as np,torch
sp='/home/jinwoo/adajepa-experiments/data_full/point_maze_medium/states.pth';s=torch.load(sp,map_location='cpu',weights_only=False).numpy();rows=[];baselines=[]
for model in ['D0','D7','S0','S7','C0','C7']:
 p=MED/model/'geometry/epoch_020.json';m=json.loads(p.read_text())['colors']['default'];ids=np.array(m['source_episode_ids']);t=np.array([x[1] for x in m['episode_start_pairs']]);y=s[ids,t+10];future=s[ids,t+15];f=np.load(p.with_suffix('.npz'))
 folds=np.array_split(np.random.default_rng(20261206).permutation(256),5)
 for color in ['default','blue','green']:
  x=f[color+'_features'][0];errors=[]
  for test in folds:
   train=np.setdiff1d(np.arange(256),test);errors.append(ridge(x[train],y[train])(x[test])-y[test])
  e=np.concatenate(errors);rows.append(dict(model=model,epoch=20,fit_color=color,test_color=color,xy_rmse=float(np.sqrt(np.mean(np.sum(e[:,:2]**2,1)))),velocity_rmse=float(np.sqrt(np.mean(np.sum(e[:,2:]**2,1))))))
 if model=='D0':
  for kind,target in [('current',y),('future',future)]:
   errs=[]
   for test in folds:
    train=np.setdiff1d(np.arange(256),test);errs.append(y[train].mean(0)-target[test])
   e=np.concatenate(errs);baselines.append(dict(kind=kind,xy_rmse=float(np.sqrt(np.mean(np.sum(e[:,:2]**2,1)))),velocity_rmse=float(np.sqrt(np.mean(np.sum(e[:,2:]**2,1))))))
 f.close()
write('medium_same_color_control.csv',rows);write('medium_mean_baseline.csv',baselines)
(P/'posthoc_manifest.json').write_text(json.dumps(dict(code_sha256=sha(__file__),protocol_sha256=sha(P/'POSTHOC_CONTROL.md'),primary_manifest_sha256=sha(P/'manifest.json'),scope='Epoch20 same-color full ridge on same primary cached data and labels'),indent=2)+'\n')
print(rows);print(baselines)
