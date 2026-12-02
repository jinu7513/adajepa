"""Exact empirical W2 on matched colors, with fixed train-only PCA and paired controls."""
from pathlib import Path
import json,hashlib,csv,itertools,time
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;OLD=R.parent/'mechanism_analysis_20261202_v1';MODELS=['D0','S0','C0','D7','S7','C7','C5','C6'];KS=[3,16,64,128,384];COLORS=['default','blue','green','redBlock'];BOOT=500

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def w2(x,y):
 c=cdist(x,y,'sqeuclidean');i,j=linear_sum_assignment(c);return float(np.sqrt(max(0.,c[i,j].mean())))
def metrics(x,y):
 shift=float(np.sum((x.mean(0)-y.mean(0))**2));full=w2(x,y);center=w2(x-x.mean(0),y-y.mean(0));paired=float(np.sqrt(np.mean(np.sum((x-y)**2,1))))
 assert np.isclose(full**2,shift+center**2,rtol=1e-8,atol=1e-10)
 assert full<=paired+1e-8
 return dict(w2=full,centered_w2=center,mean_shift=np.sqrt(shift),mean_shift_fraction=shift/(full**2) if full>1e-12 else np.nan,paired_rms=paired,paired_centered_rms=np.sqrt(max(0.,paired**2-shift)),rematching_fraction=1-full**2/paired**2 if paired>1e-12 else np.nan)
def write(p,rows):
 keys=list(dict.fromkeys(k for row in rows for k in row))
 with open(p,'w') as f:w=csv.DictWriter(f,keys,lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
 start=time.time();sources=json.loads((OLD/'P2_manifest.json').read_text())['sources'];p=R.parent/'training_geometry_20261202/color_baseline_comparison/D0_features.npz';sources['D0']={'path':str(p),'sha256':sha(p)}
 rows=[];ci=[];manifest={'models':MODELS,'k':KS,'colors':COLORS,'n_train_per_color':256,'n_validation_windows':128,'bootstrap_draws':BOOT,'bootstrap_seed':20261226,'fit':'centered TRAIN pooled default/blue/green state PCA, no whitening; red never fits basis','metric':'exact uniform empirical quadratic W2 via minimum-cost bipartite assignment; not Gaussian/FID or Sinkhorn','normalization':'train/default radius sqrt(sum coordinate variances); projected radius and full384 radius both recorded; no per-color standardization before raw W2','uncertainty':'paired resampling of21validation trajectories, all their windows retained; basis/scales fixed; exploratory conditional empirical-distribution intervals, no training-seed inference','sources':{},'method_reference':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html','scope':'CPU only, cached frozen visual states; not proof of planning robustness or state identity'}
 reference=None
 for m in MODELS:
  src=Path(sources[m]['path']);assert sha(src)==sources[m]['sha256'];a=dict(np.load(src));pairs=a['val_default_pairs'];eps=np.unique(pairs[:,0]);assert len(eps)==21
  if reference is None:reference=pairs
  else:assert np.array_equal(reference,pairs)
  for c in COLORS:assert np.array_equal(a[f'val_{c}_pairs'],pairs) and np.array_equal(a[f'val_{c}_state'],a['val_default_state'])
  train=np.concatenate([a[f'train_{c}_z'] for c in COLORS[:3]]).astype(float);mean=train.mean(0);_,s,v=np.linalg.svd(train-mean,full_matrices=False);u=v.T;assert u.shape==(384,384) and np.allclose(u.T@u,np.eye(384),atol=1e-10)
  manifest['sources'][m]=sources[m];rng=np.random.default_rng(20261226);resamples=[np.concatenate([np.where(pairs[:,0]==e)[0] for e in rng.choice(eps,len(eps),replace=True)]) for _ in range(BOOT)]
  for rep in ['state','observed_transition']:
   def feat(split,c):return a[f'{split}_{c}_z'].astype(float) if rep=='state' else a[f'{split}_{c}_next'].astype(float)-a[f'{split}_{c}_z'].astype(float)
   train_default=feat('train','default');train_def_scores=(train_default-(mean if rep=='state' else 0))@u;radius_full=float(np.sqrt(np.var(train_default,axis=0).sum()))
   scores={c:(feat('val',c)-(mean if rep=='state' else 0))@u for c in COLORS}
   for k in KS:
    radius=float(np.sqrt(np.var(train_def_scores[:,:k],axis=0).sum()))
    for color in COLORS[1:]:
     x,y=scores['default'][:,:k],scores[color][:,:k];vals=metrics(x,y);base={'model':m,'representation':rep,'color_a':'default','color_b':color,'k':k,'train_pooled_state_variance_fraction':float((s[:k]**2).sum()/(s**2).sum()),'train_default_radius_k':radius,'train_default_radius_full':radius_full,'n_windows':128,'n_trajectories':21}
     rows.append(base|vals|{'w2_over_default_radius':vals['w2']/radius,'w2_over_full_default_radius':vals['w2']/radius_full,'paired_over_default_radius':vals['paired_rms']/radius,'centered_w2_over_default_radius':vals['centered_w2']/radius})
     # Primary uncertainty: red at3D/full, plus paired controls. All dimensions retain point estimates.
     if color=='redBlock' and k in [3,384]:
      boot=[]
      for ix in resamples:
       mm=metrics(x[ix],y[ix]);boot.append([mm['w2']/radius,mm['centered_w2']/radius,mm['paired_rms']/radius])
      bb=np.array(boot)
      for j,key in enumerate(['w2_over_default_radius','centered_w2_over_default_radius','paired_over_default_radius']):
       ci.append(base|{'metric':key,'estimate':rows[-1][key],'ci_low':float(np.percentile(bb[:,j],2.5)),'ci_high':float(np.percentile(bb[:,j],97.5))})
  print(m,'done',round(time.time()-start,1),flush=True)
 write(R/'distances.csv',rows);write(R/'bootstrap_summary.csv',ci);manifest['elapsed_seconds']=time.time()-start;manifest['script_sha256']=sha(__file__);(R/'manifest.json').write_text(json.dumps(manifest,indent=2))
 fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
 for row,rep in enumerate(['state','observed_transition']):
  for col,m in enumerate(['D7','S7','C7']):
   ax=axs[row,col]
   for c in COLORS[1:]:
    rr=[r for r in rows if r['model']==m and r['representation']==rep and r['color_b']==c];ax.plot(KS,[r['w2_over_full_default_radius'] for r in rr],'o-',label=c)
   rr=[r for r in rows if r['model']==m and r['representation']==rep and r['color_b']=='redBlock'];ax.plot(KS,[r['paired_rms']/r['train_default_radius_full'] for r in rr],'--',color='black',label='paired red RMS')
   ax.set_title(m+' / '+rep.replace('_',' '));ax.set_xscale('log',base=2);ax.set_xlabel('Retained train-pooled state PCs');ax.set_ylabel('Distance / full train-default radius');ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.suptitle('Exact empirical Wasserstein-2 across matched appearance changes\nSame train-only PCA per model;128validation windows/21trajectories. Dashed paired control preserves physical-state correspondence.')
 (R/'figures').mkdir(exist_ok=True)
 for ext in ['png','pdf']:fig.savefig(R/'figures'/f'color_w2_dimension.{ext}',dpi=180)
 plt.close(fig)
 fig,ax=plt.subplots(1,2,figsize=(13,5),layout='constrained')
 for axis,k in zip(ax,[3,384]):
  mm=MODELS[:6];xx=np.arange(len(mm))
  for off,metric,label in [(-.25,'w2_over_default_radius','W2'),(0,'centered_w2_over_default_radius','Centered W2'),(.25,'paired_over_default_radius','Paired RMS')]:
   rr=[next(r for r in ci if r['model']==m and r['representation']=='state' and r['k']==k and r['metric']==metric) for m in mm];yy=np.array([r['estimate'] for r in rr]);lo=np.array([r['ci_low'] for r in rr]);hi=np.array([r['ci_high'] for r in rr]);axis.errorbar(xx+off,yy,yerr=[np.maximum(0,yy-lo),np.maximum(0,hi-yy)],fmt='o',capsize=3,label=label)
  axis.set_xticks(xx,mm);axis.set_yscale('log');axis.set_title(f'Default vs red / {k} dimensions');axis.set_ylabel('Distance / projected train-default radius');axis.grid(alpha=.2);axis.legend()
 fig.suptitle('Offset, distribution deformation and matched-state change are different\n500paired trajectory bootstrap draws; fixed train basis/scale. Low distance alone does not establish useful state information.')
 for ext in ['png','pdf']:fig.savefig(R/'figures'/f'color_w2_offset_paired.{ext}',dpi=180)
 plt.close(fig)
 print('COMPLETE',time.time()-start,flush=True)
if __name__=='__main__':main()
