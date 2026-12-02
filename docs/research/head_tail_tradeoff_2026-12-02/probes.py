"""Grouped train-only ridge probes, full-feature scale shared across head/tail."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
KS=[4,8,16,32,64,128];ALPHAS=np.array([1e-4,1e-3,.01,.1,1.,10.,100.,1000.]);MODELS=['C5','C6','C7','D7','S0','C0','S7'];COLORS=['default','redBlock']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def basis(z):
 mu=z.mean(0);_,s,v=np.linalg.svd(z-mu,full_matrices=True)
 return v.T,s*s

def ridge_grid(x,y,vx,scale):
 xm=x.mean(0);ym=y.mean(0);ys=y.std(0).clip(1e-6);z=(x-xm)/scale;vz=(vx-xm)/scale
 eig,u=np.linalg.eigh(z@z.T);eig=np.maximum(eig,0);right=u.T@((y-ym)/ys);left=vz@z.T@u
 return np.stack([(left@(right/(eig[:,None]+a)))*ys+ym for a in ALPHAS])

def project(x,u,band,k):
 if band=='full':return x
 return x@u[:,:k] if band=='head' else x@u[:,k:]

def main():
 t=time.time();sources=json.loads((R.parent/'mechanism_analysis_20261202_v1/P2_manifest.json').read_text())['sources'];rows=[];choices=[];hashes={};configs=[('full',384)]+[(b,k) for k in KS for b in ['head','tail']];predstore={}
 for m in MODELS:
  p=sources[m]['path'];assert sha(p)==sources[m]['sha256'];hashes[p]=sha(p);a=dict(np.load(p));ep=a['train_default_pairs'][:,0];vep=a['val_default_pairs'][:,0];eps=np.random.default_rng(20261228).permutation(np.unique(ep));folds=np.array_split(eps,3);z=a['train_default_z'].astype(float);fu,power=basis(z)
  tasks={}
  for split in ['train','val']:
   st=a[split+'_default_state'];d=a[split+'_default_physical_delta'];act=a[split+'_default_actions']
   tasks[split]={'state':np.c_[st[:,:2],np.sin(st[:,2]),np.cos(st[:,2])], 'delta':np.c_[d,act]}
  for task,groups in [('state',{'block_xy':[0,1],'angle_sincos':[2,3]}),('delta',{'block_displacement':[0,1],'block_rotation':[2],'action':list(range(3,13))})]:
   x=z if task=='state' else (a['train_default_next']-a['train_default_z']).astype(float);y=tasks['train'][task];vy=tasks['val'][task];vx={c:a['val_'+c+'_z'].astype(float) if task=='state' else (a['val_'+c+'_next']-a['val_'+c+'_z']).astype(float) for c in COLORS};cv={cfg:[] for cfg in configs}
   for held in folds:
    mask=np.isin(ep,held);u,_=basis(z[~mask]);scale=max(float(np.sqrt(np.mean(np.var(x[~mask],axis=0)))),1e-8);ys=y[~mask].std(0).clip(1e-6)
    for cfg in configs:
     xx=project(x,u,*cfg);pred=ridge_grid(xx[~mask],y[~mask],xx[mask],scale);cv[cfg].append(np.mean(((pred-y[mask])/ys)**2,axis=1))
   scale=max(float(np.sqrt(np.mean(np.var(x,axis=0)))),1e-8)
   for band,k in configs:
    scores=np.mean(cv[band,k],axis=0);tx=project(x,fu,band,k);pv={c:ridge_grid(tx,y,project(vx[c],fu,band,k),scale) for c in COLORS}
    for target,ids in groups.items():
     ai=int(np.argmin(scores[:,ids].mean(1)));choices.append(dict(model=m,task=task,target=target,band=band,k=k,alpha=ALPHAS[ai],cv_standardized_mse=float(scores[ai,ids].mean()),full_feature_rms=scale))
     for c in COLORS:
      pred=pv[c][ai][:,ids];truth=vy[:,ids];err=np.mean((pred-truth)**2,axis=1);base=np.mean((truth-y[:,ids].mean(0))**2,axis=1);nmse=float(err.mean()/base.mean());rows.append(dict(model=m,color=c,target=target,band=band,k=k,dimension=384 if band=='full' else k if band=='head' else 384-k,coordinate_rmse=float(np.sqrt(err.mean())),euclidean_rmse=float(np.sqrt(err.mean()*len(ids))),mse_vs_train_constant=nmse,alpha=ALPHAS[ai],training_windows=len(z),validation_windows=len(vy),validation_trajectories=len(np.unique(vep)),train_state_variance_fraction=1. if band=='full' else float(power[:k].sum()/power.sum()) if band=='head' else float(1-power[:k].sum()/power.sum())))
      predstore[f'{m}_{c}_{target}_{band}{k}_mse']=err;predstore[f'{m}_{c}_{target}_baseline']=base
  predstore[f'{m}_val_episode']=vep
  print(m,'done',round(time.time()-t,1),flush=True)
 pd.DataFrame(rows).to_csv(R/'physical_action_probes.csv',index=False);pd.DataFrame(choices).to_csv(R/'probe_hyperparameters.csv',index=False);np.savez_compressed(R/'probe_errors_private.npz',**predstore)
 (R/'probe_manifest.json').write_text(json.dumps(dict(sources=hashes,script_sha256=sha(__file__),elapsed_seconds=time.time()-t,fold_seed=20261228,alphas=ALPHAS.tolist(),models=MODELS,colors=COLORS,PCA='train/default; full 384D orthogonal completion; refit inside grouped train CV',scale='one full-feature RMS per task per training fit, shared across head/tail/full; target-standardized CV per target group',note='Tail dimensions include numerical nullspace. No axis whitening. Validation red never used to select ridge.'),indent=2))
if __name__=='__main__':main()
