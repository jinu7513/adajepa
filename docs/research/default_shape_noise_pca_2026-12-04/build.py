"""Cache-only default-color T/L/SNP5 geometry; keep existing TRAIN-only axes."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
R=Path(__file__).resolve().parent
LIVE=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16')
S7=Path('/home/jinwoo/adajepa-visual-robustness/reports/s7_top_axes_ood_20261202')
MODELS=['D7','S7','C7'];CONDS=['default','L','snp5']
LABEL={'default':'T (clean)','L':'L (new physical replay)','snp5':'T + SNP5'}
COLOR={'default':'#505050','L':'#a656ce','snp5':'#e69f00'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
 with (R/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
 source=json.loads((R.parent/'color_wasserstein_2026-12-02/manifest.json').read_text())['sources']
 records=[];points=[];models={};provenance={};reference={};checks=[]
 for m in MODELS:
  assert sha(source[m]['path'])==source[m]['sha256']
  with np.load(source[m]['path']) as a:
   train=np.concatenate([a[f'train_{c}_z'] for c in ['default','blue','green']]).astype(float)
   mean=train.mean(0);_,s,v=np.linalg.svd(train-mean,full_matrices=False)
   for j in range(3):
    if v[j,np.argmax(abs(v[j]))]<0:v[j]*=-1
   radius=np.sqrt(np.var(a['train_default_z'].astype(float),axis=0).sum())
  data={};files={}
  for c in CONDS:
   p=S7/f'{c}_features_private.npz' if m=='S7' else LIVE/f'robustness_suite_20261201/analysis/{m}/features.npz'
   with np.load(p) as a:
    data[c]={k:a[k if m=='S7' else f'{c}_{k}'].copy() for k in ['z','episode','transition','actions','physical_state']}
   files[str(p)]=sha(p)
   d=data[c];assert d['z'].shape==(270,384) and np.isfinite(d['z']).all()
   assert len(np.unique(d['episode']))==15
   if c not in reference:reference[c]=d
   for k in ['episode','transition','actions','physical_state']:assert np.array_equal(d[k],reference[c][k]),(m,c,k)
  for c in ['L','snp5']:
   for k in ['episode','transition','actions']:assert np.array_equal(data['default'][k],data[c][k])
  assert np.array_equal(data['default']['physical_state'],data['snp5']['physical_state'])
  assert not np.array_equal(data['default']['physical_state'],data['L']['physical_state'])
  full={c:(data[c]['z'].astype(float)-mean)/radius for c in CONDS}
  xyz={c:full[c]@v[:3].T for c in CONDS}
  models[m]={'xyz':xyz,'variance':float((s[:3]**2).sum()/(s**2).sum())}
  provenance[m]={'basis_source':source[m],'feature_sources':files,'radius':float(radius),'train_top3_variance':models[m]['variance']}
  for c in CONDS:
   for i,x in enumerate(xyz[c]):points.append(dict(model=m,condition=c,episode=int(data[c]['episode'][i]),transition=int(data[c]['transition'][i]),pc1=x[0],pc2=x[1],pc3=x[2]))
  for c in ['L','snp5']:
   for k,f in [(3,xyz),(384,full)]:
    x,y=f['default'],f[c];cost=cdist(x,y,'sqeuclidean');ii,jj=linear_sum_assignment(cost)
    records.append(dict(model=m,condition=c,dimensions=k,w2_over_train_radius=float(np.sqrt(np.maximum(0,cost[ii,jj].mean()))),centroid_shift_over_train_radius=float(np.linalg.norm(x.mean(0)-y.mean(0))),paired_state_rms_over_train_radius=float(np.sqrt(np.sum((x-y)**2,axis=1).mean())) if c=='snp5' else 'NA_different_physics'))
  checks.append(f'{m}: finite 270x384 features; 15 trajectories; cross-model identity; T/SNP5 state equality; T/L action-time equality and state inequality')
 write('metrics.csv',records);write('projected_points.csv',points)
 manifest=dict(models=provenance,epoch=5,joint_training_seed=0,conditions=CONDS,color='default (#778899)',cohort='270 windows /15 validation trajectories; differs from earlier128-window color plots',basis='Same768 pooled TRAIN default/blue/green states and deterministic signs as four-color PCA; no L/SNP/red fitting or selection; no whitening',normalizer='Full384D TRAIN/default centered RMS radius per model',validation=checks,script_sha256=sha(__file__),compute='Existing cache only; CPU2threads; no encoder inference/training/deployment')
 (R/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 plt.rcParams.update({'font.size':9,'savefig.dpi':130})
 def panel(ax,m,cs):
  xyz=models[m]['xyz'];allx=np.concatenate(list(xyz.values()));mid=(allx.max(0)+allx.min(0))/2;half=np.ptp(allx,axis=0).max()*.55
  for c in cs:ax.scatter(*xyz[c].T,s=9,alpha=.65,c=COLOR[c],label=LABEL[c],depthshade=False)
  for i,fun in enumerate([ax.set_xlim,ax.set_ylim,ax.set_zlim]):fun(mid[i]-half,mid[i]+half)
  ax.set_box_aspect((1,1,1));ax.view_init(22,-55)
  ax.set_xlabel('PC1 / TRAIN radius');ax.set_ylabel('PC2 / TRAIN radius');ax.set_zlabel('PC3 / TRAIN radius')
  ax.set_title(f'{m} | TRAIN top3 variance {models[m]["variance"]:.1%}')
 def save(fig,name):
  for ext in ['png','pdf']:fig.savefig(R/f'{name}.{ext}',bbox_inches='tight',pad_inches=.5)
  plt.close(fig)
 fig=plt.figure(figsize=(16,5.4))
 for j,m in enumerate(MODELS):
  ax=fig.add_subplot(1,3,j+1,projection='3d');panel(ax,m,CONDS);ax.legend(fontsize=7,loc='upper right')
 fig.suptitle('Default color: clean T / real L / SNP5 | 270 validation windows per condition\nCommon TRAIN-only axes per model; L changes physical trajectories as well as shape',y=1.03)
 fig.subplots_adjust(wspace=.2,right=.94);save(fig,'default_T_L_SNP5_3d')
 fig=plt.figure(figsize=(16,10))
 for i,c in enumerate(['L','snp5']):
  for j,m in enumerate(MODELS):
   ax=fig.add_subplot(2,3,i*3+j+1,projection='3d');panel(ax,m,['default',c]);ax.legend(fontsize=8)
 fig.suptitle('Default color: clean T versus L (top) and SNP5 (bottom)\nIdentical axes/limits within model; T/L is not a same-state appearance intervention',y=.99)
 fig.subplots_adjust(hspace=.18,wspace=.2,right=.94,top=.91);save(fig,'condition_pairs_3d')
 print(json.dumps(records,indent=2))
if __name__=='__main__':main()
