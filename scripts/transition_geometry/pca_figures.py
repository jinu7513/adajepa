"""Physical-color PCA maps from corrected v4 features; default-train fitting only."""
from pathlib import Path
import json,csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from scripts.factorial16 import OUT,sha256
from scripts.probe_transition_subspaces import REPLAYS
ROOT=OUT/'transition_geometry_followup/20261201_v2'
DEST=ROOT/'pca_visualization_v4';DEST.mkdir(exist_ok=True)
IDS=['C5','C6','C7','D7'];data={};metrics=[]
for name in IDS:
 p=ROOT/'exact_pose_probes_v4'/name
 a=dict(np.load(p/'features.npz'));b=dict(np.load(p/'pca.npz'));result=json.loads((p/'results.json').read_text())
 assert result['protocol']['version']=='exact-pose-probe-v4'
 data[name]=(a,b,result)
a=data['C7'][0];xyblock=a['default_physical_state'][:,:2]
traces={int(np.load(p)['episode']):np.load(p)['states'] for p in REPLAYS.glob('val_*.npz')}
xyagent=np.array([traces[int(e)][int(t)*5,:2] for e,t in zip(a['default_episode'],a['default_transition'])])
def colors(xy):
 # Absolute coordinates, same mapping in all models/domains; no model-wise scaling.
 uv=np.clip(xy/512,0,1)
 return hsv_to_rgb(np.column_stack([.75*uv[:,0],np.full(len(uv),.8),.35+.65*uv[:,1]]))
for color in ['default','redBlock']:
 fig,axes=plt.subplots(2,5,figsize=(18,7),layout='constrained')
 for ri,(label,xy) in enumerate([('Pusher position',xyagent),('Block position',xyblock)]):
  rgb=colors(xy);ax=axes[ri,0];ax.scatter(xy[:,0],xy[:,1],c=rgb,s=12);ax.set_xlim(0,512);ax.set_ylim(512,0);ax.set_aspect('equal');ax.set_title(label+' (physical)');ax.set_xlabel('x');ax.set_ylabel('y')
  for ci,name in enumerate(IDS,1):
   f,b,r=data[name];u=b['state_pca_basis'][:,:2];score=(f[color+'_z']-b['state_mean'])@u
   shared=np.concatenate([(f[c+'_z']-b['state_mean'])@u for c in ['default','redBlock']]);low=shared.min(0);high=shared.max(0);pad=np.maximum((high-low)*.06,1e-5)
   ax=axes[ri,ci];ax.scatter(score[:,0],score[:,1],c=rgb,s=12,alpha=.8);ax.set_xlim(low[0]-pad[0],high[0]+pad[0]);ax.set_ylim(low[1]-pad[1],high[1]+pad[1]);ax.set_aspect('equal',adjustable='box')
   ev=b['state_pca_power'][:2].sum()/b['state_pca_power'].sum();rank=r['analysis']['colors'][color]['ranks']['state']['centered']['erank_covariance']
   ax.set_title(f'{name}: PC1+2 train var {ev:.1%}\nvalidation erank {rank:.1f}');ax.set_xlabel('PC1');ax.set_ylabel('PC2')
 fig.suptitle(f'State latent PCA — {color}; identical270 validation windows /15 trajectories\nPhysical position determines point color; each model has its own default-train PCA',fontsize=13)
 for ext in ['png','pdf']:fig.savefig(DEST/f'state_physical_map_{color}.{ext}',dpi=170)
 plt.close(fig)
fig,axes=plt.subplots(2,4,figsize=(16,8),layout='constrained')
for ci,name in enumerate(IDS):
 f,b,r=data[name]
 for ri,(key,basis,mean) in enumerate([('z',b['state_pca_basis'],b['state_mean']),('observed_delta',b['observed_transition_pca_basis'],f['train_observed_delta'].mean(0))]):
  u=basis[:,:2];x=(f['default_'+key]-mean)@u;y=(f['redBlock_'+key]-mean)@u
  ax=axes[ri,ci]
  for a,z in zip(x,y):ax.plot([a[0],z[0]],[a[1],z[1]],color='gray',alpha=.2,lw=.6)
  ax.scatter(x[:,0],x[:,1],s=10,c='#31688e',label='default');ax.scatter(y[:,0],y[:,1],s=10,c='#d1495b',marker='x',label='red')
  # Display proportion of raw domain difference captured by these2PCs.
  diff=f['redBlock_'+key]-f['default_'+key];total=np.square(diff).sum();frac=float(np.square(diff@u).sum()/total) if total>0 else None
  train=f['train_'+key].astype(float);s=np.linalg.svd(train-train.mean(0),compute_uv=False);ev=float(np.square(s[:2]).sum()/np.square(s).sum())
  ax.set_title(f'{name} / {"state" if ri==0 else "observed transition"}\nPC1+2 train variance {ev:.1%}');ax.set_aspect('equal',adjustable='box');ax.set_xlabel('PC1');ax.set_ylabel('PC2');ax.legend(fontsize=8)
  metrics.append(dict(id=name,feature=key,train_top2_variance_fraction=ev,paired_color_difference_energy_in_top2=frac,validation_windows=len(x)))
fig.suptitle('Paired appearance shift in fixed PCA coordinates\nLines join the SAME physical state/transition; PCA fits default train only. Axes are not aligned between models.',fontsize=13)
for ext in ['png','pdf']:fig.savefig(DEST/f'paired_color_pca.{ext}',dpi=170)
plt.close(fig)
with (DEST/'projection_metrics.csv').open('w') as h:
 w=csv.DictWriter(h,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
(DEST/'protocol.json').write_text(json.dumps(dict(models=IDS,train_windows=864,validation_windows=270,train_trajectories=48,validation_trajectories=15,fit='centered train/default only; no whitening; model-specific basis',physical_color='HSV(hue=.75*x/512,saturation=.8,value=.35+.65*y/512); fixed absolute mapping',source_hashes={name:sha256(ROOT/'exact_pose_probes_v4'/name/'features.npz') for name in IDS}),indent=2))
(DEST/'README.md').write_text('''# Physical PCA maps and paired appearance shifts

Reference: https://agenticlearning.ai/content-geometry-tradeoff/ . This is a visualization inspired by the physical-position coloring, not a reproduction of their method or benchmark.

state_physical_map_default/redBlock: rows color exactly the same state-PCA points by pusher position and block position, respectively. Reference panels show physicalXY. Same RGB means same physical position. Absolute512-unit coordinate coloring is shared between all models/domains. Default/red panels use the same limits within each model. PCA fits train/default only; these plots show held-out15 trajectories/270 windows, not a uniform sweep of the configuration space. Temporal dependence and behavior-policy correlation can create apparent maps. Models have separate PCA coordinates; orientation and scale are not directly comparable across models.

paired_color_pca: paired same-physics points default/red and connecting segments. State row uses train-state basis; transition row uses train-observed-transition basis. No red fitting or Procrustes alignment. Small2D shifts do not prove full-dimensional invariance: projection_metrics.csv reports the fraction of the actual color difference visible in these2 PCs. A low PCA variance fraction means this is a small view of the latent, not evidence of collapse.

For mechanism claims, accompany PCA with block/pusher readouts, candidate action effects and control performance. Smooth geometry and retained object information are distinct. A controlled pose sweep with independently varied pusher/block/angle would be a stronger next experiment than interpreting correlated trajectory clouds as a disentangled map.
''')
print(DEST)
print(json.dumps(metrics,indent=2))
