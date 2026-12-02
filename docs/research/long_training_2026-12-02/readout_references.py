"""Frozen target/copy physical readout references, not mathematical error bounds."""
from pathlib import Path
import csv,numpy as np
R=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/frozen_predictor_2x2_20261202');Q=Path(__file__).resolve().parent;rows=[]
for m in ['C6','C7']:
 probe=np.load(R/'cache'/f'{m}_physical_probe.npz')
 for c in ['default','blue','green','redBlock']:
  a=np.load(R/'cache'/f'{m}_val_{c}.npz');truth=a['states'][:,3]
  for label,index in [('encoded_target',3),('copy_current',2)]:
   pred=(a['z'][:,index,:384]-probe['mean'])/probe['scale']@probe['coef']+probe['bias'];angle=np.arctan2(pred[:,4],pred[:,5])-truth[:,4];angle=np.arctan2(np.sin(angle),np.cos(angle))
   rows.append(dict(encoder=m,color=c,reference=label,windows=len(truth),trajectories=len(np.unique(a['pairs'][:,0])),agent_xy_rmse_px=float(np.sqrt(np.mean(np.sum((pred[:,:2]-truth[:,:2])**2,1)))),block_xy_rmse_px=float(np.sqrt(np.mean(np.sum((pred[:,2:4]-truth[:,2:4])**2,1)))),block_angle_mae_deg=float(np.mean(abs(angle))*180/np.pi)))
with (Q/'readout_references.csv').open('w') as f:w=csv.DictWriter(f,list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
