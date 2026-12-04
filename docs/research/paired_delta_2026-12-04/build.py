"""Paired action-conditioned temporal deltas: cache-only, full-space primary metrics."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
MODELS=['D7','S7','C7'];CONDS=['default','redBlock','snp5','L']
LIVE=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/robustness_suite_20261201/analysis')
S7=Path('/home/jinwoo/adajepa-visual-robustness/reports/s7_top_axes_ood_20261202')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
 with (R/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def stats(x,y):
 nx=np.linalg.norm(x,axis=1);ny=np.linalg.norm(y,axis=1);ok=(nx>1e-10)&(ny>1e-10)
 return dict(cosine_mean=float(np.mean(np.sum(x[ok]*y[ok],axis=1)/(nx[ok]*ny[ok]))),cosine_valid=int(ok.sum()),rms_norm_ratio=float(np.sqrt(np.sum(y*y)/np.sum(x*x))),relative_mse=float(np.sum((y-x)**2)/np.sum(x*x)))
def main():
 sources=json.loads((R.parent/'color_wasserstein_2026-12-02/manifest.json').read_text())['sources']
 rows=[];cross=[];trajectory=[];pts=[];models={};provenance={};ref={};checks=[]
 for m in MODELS:
  src=sources[m];assert sha(src['path'])==src['sha256']
  with np.load(src['path']) as a:
   train=np.concatenate([a[f'train_{c}_next'].astype(float)-a[f'train_{c}_z'].astype(float) for c in ['default','blue','green']])
   _,s,v=np.linalg.svd(train-train.mean(0),full_matrices=False)
   for j in range(3):
    if v[j,np.argmax(abs(v[j]))]<0:v[j]*=-1
   radius=float(np.sqrt(np.mean(np.sum((a['train_default_next'].astype(float)-a['train_default_z'].astype(float))**2,axis=1))))
  data={};hashes={}
  for c in CONDS:
   p=S7/f'{c}_features_private.npz' if m=='S7' else LIVE/m/'features.npz'
   with np.load(p) as a:data[c]={k:a[k if m=='S7' else f'{c}_{k}'].copy() for k in ['z','next_z','observed_delta','predicted_delta','physical_state','physical_delta','actions','episode','transition','moving']}
   hashes[str(p)]=sha(p);d=data[c]
   for k in ['observed_delta','predicted_delta']:d[k]=d[k].astype(float);assert d[k].shape==(270,384) and np.isfinite(d[k]).all()
   assert np.allclose(d['observed_delta'],d['next_z']-d['z'],rtol=1e-6,atol=1e-6)
   if c not in ref:ref[c]=d
   for k in ['physical_state','physical_delta','actions','episode','transition']:assert np.array_equal(ref[c][k],d[k])
  for c in CONDS[1:]:
   for k in ['episode','transition','actions']:assert np.array_equal(data['default'][k],data[c][k])
   if c!='L':
    for k in ['physical_state','physical_delta']:assert np.array_equal(data['default'][k],data[c][k])
  assert not np.array_equal(data['L']['physical_state'],data['default']['physical_state'])
  projections={}
  for c,d in data.items():
   obs,pred=d['observed_delta'],d['predicted_delta']
   for group,mask in [('all',np.ones(270,dtype=bool)),('moving',d['moving'].astype(bool))]:
    st=stats(obs[mask],pred[mask]);rows.append(dict(model=m,condition=c,subset=group,n=int(mask.sum()),**st,observed_rms_over_train_delta_rms=float(np.sqrt(np.mean(np.sum(obs[mask]**2,axis=1)))/radius)))
   for ep in np.unique(d['episode']):
    mask=d['episode']==ep;trajectory.append(dict(model=m,condition=c,episode=int(ep),**stats(obs[mask],pred[mask])))
   projections[c]={k:d[k]@v[:3].T/radius for k in ['observed_delta','predicted_delta']}
   for kind,xyz in projections[c].items():
    for i,x in enumerate(xyz):pts.append(dict(model=m,condition=c,kind=kind,episode=int(d['episode'][i]),transition=int(d['transition'][i]),pc1=x[0],pc2=x[1],pc3=x[2]))
  for c in ['redBlock','snp5']:
   for k in ['observed_delta','predicted_delta']:cross.append(dict(model=m,condition=c,kind=k,**stats(data['default'][k],data[c][k])))
  models[m]=dict(projections=projections,variance=float((s[:3]**2).sum()/(s**2).sum()))
  provenance[m]=dict(train_source=src,feature_sources=hashes,train_default_delta_rms=radius,transition_pca_top3_variance=models[m]['variance'])
  checks.append(f'{m}:270x384 finite; observed delta identity; physical state/delta and action/window pairing across models and T/red/SNP5; L action/time paired but states differ')
 write('prediction_agreement.csv',rows);write('appearance_delta_agreement.csv',cross);write('per_trajectory_prediction.csv',trajectory);write('projected_deltas.csv',pts)
 (R/'manifest.json').write_text(json.dumps(dict(models=provenance,checks=checks,checkpoint='Existing joint seed0 epoch5',cohort='270 windows,15 validation trajectories per condition',prediction='Three observed frames, five underlying action steps per transition; full action/proprio path retained in predictor; metric visual latent only',pca='Centered pooled TRAIN observed-delta SVD,256 windows per default/blue/green; apply basis to uncentered delta vectors so zero remains zero; no red/noise/L fit; NOT prior state PCA axes',normalization='TRAIN/default observed-delta RMS magnitude; distinct from prior state radius',script_sha256=sha(__file__),compute='CPU2threads cache-only; no inference/training/deployment'),indent=2)+'\n')
 plt.rcParams.update({'font.size':9,'savefig.dpi':125})
 def save(fig,name):
  for ext in ['png','pdf']:fig.savefig(R/f'{name}.{ext}',bbox_inches='tight',pad_inches=.4)
  plt.close(fig)
 fig,axs=plt.subplots(1,3,figsize=(14,4))
 for ax,key,title in zip(axs,['cosine_mean','rms_norm_ratio','relative_mse'],['Predicted vs observed: mean cosine','Predicted / observed RMS magnitude','Prediction error / copy-current error']):
  mat=np.array([[next(r[key] for r in rows if r['model']==m and r['condition']==c and r['subset']=='all') for c in CONDS] for m in MODELS]);im=ax.imshow(mat,aspect='auto',cmap='viridis')
  for i in range(3):
   for j in range(4):ax.text(j,i,f'{mat[i,j]:.3f}',ha='center',va='center',color='white' if mat[i,j]<(mat.min()+mat.max())/2 else 'black')
  ax.set_xticks(range(4),['default','red','SNP5','L']);ax.set_yticks(range(3),MODELS);ax.set_title(title,fontsize=10);fig.colorbar(im,ax=ax,shrink=.75)
 fig.suptitle('Full384D temporal-delta prediction | matched observations/actions across models within condition\n270 windows /15 trajectories; L uses different physical trajectories',y=1.08);fig.tight_layout();save(fig,'prediction_agreement')
 fig=plt.figure(figsize=(17,12))
 for j,m in enumerate(MODELS):
  proj=models[m]['projections'];a=np.concatenate([x for d in proj.values() for x in d.values()]);lim=np.abs(a).max()*1.05
  for i,c in enumerate(CONDS):
   ax=fig.add_subplot(4,3,i*3+j+1,projection='3d')
   for kind,color,label in [('observed_delta','#3b78b5','observed'),('predicted_delta','#e68632','predicted')]:ax.scatter(*proj[c][kind].T,s=4,alpha=.5,c=color,label=label,depthshade=False)
   for fun in [ax.set_xlim,ax.set_ylim,ax.set_zlim]:fun(-lim,lim)
   ax.set_box_aspect((1,1,1));ax.view_init(22,-55);ax.set_title(f'{m} / {c.replace("redBlock","red")}');ax.set_xlabel('delta PC1');ax.set_ylabel('delta PC2');ax.set_zlabel('delta PC3');ax.tick_params(labelsize=6)
   if i==0:ax.legend(fontsize=7)
 fig.suptitle('Observed and predicted temporal deltas in TRAIN observed-delta PCs\nModel-specific axes; no centering at projection, zero means no visual change; full384D metrics are primary',y=.99)
 fig.subplots_adjust(hspace=.3,wspace=.2,top=.92,right=.95);save(fig,'delta_pca_3d')
 print(json.dumps(dict(prediction=[r for r in rows if r['subset']=='all'],appearance=cross),indent=2))
if __name__=='__main__':main()
