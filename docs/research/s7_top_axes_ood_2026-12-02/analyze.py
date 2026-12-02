"""Apply unchanged TRAIN-default PCA/readouts to a five-condition replay bank."""
from pathlib import Path
import sys,json,time
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent;OLD=R.parent/'head_tail_tradeoff_20261202';sys.path.insert(0,str(OLD))
from probes import basis,project,ridge_grid,ALPHAS,sha
CONDS=['default','redBlock','snp1','snp5','L'];KS=[4,8,16,32,64,128];CONFIGS=[('full',384)]+[(b,k) for k in KS for b in ['head','tail']]
GROUPS={'state':{'block_xy':[0,1],'angle_sincos':[2,3]},'delta':{'block_displacement':[0,1],'block_rotation':[2],'action':list(range(3,13))}}
def targets(st,d,act):return {'state':np.c_[st[:,:2],np.sin(st[:,2]),np.cos(st[:,2])],'delta':np.c_[d,act]}
def main():
 t=time.time();source=R.parent/'training_geometry_20261202/S7_e5/features.npz';a=dict(np.load(source));oldmanifest=json.load(open(OLD/'probe_manifest.json'));assert sha(source)==oldmanifest['sources'][str(source)]
 hp=pd.read_csv(OLD/'probe_hyperparameters.csv');hp=hp[hp.model=='S7'];published=pd.read_csv(OLD/'physical_action_probes.csv');published=published[published.model=='S7'];ext=json.load(open(R/'extraction_manifest.json'));val={}
 for c in CONDS:
  p=R/f'{c}_features_private.npz';assert sha(p)==ext['features'][c]['sha256'];val[c]=dict(np.load(p))
 z=a['train_default_z'].astype(float);u,power=basis(z);tr=targets(a['train_default_state'],a['train_default_physical_delta'],a['train_default_actions']);vtargets={c:targets(v['physical_state'],v['physical_delta'],v['actions']) for c,v in val.items()};vep=val['default']['episode'];episodes=np.unique(vep);assert len(episodes)==15;draw=np.random.default_rng(20261247).integers(15,size=(10000,15));errors={};base={};per=[];rows=[];parity=[]
 for task,groups in GROUPS.items():
  x=z if task=='state' else (a['train_default_next']-a['train_default_z']).astype(float);y=tr[task];scale=max(float(np.sqrt(np.mean(np.var(x,axis=0)))),1e-8)
  for band,k in CONFIGS:
   tx=project(x,u,band,k)
   # Recover original128-window diagnostics: original alpha, feature scale, and basis.
   for c in ['default','redBlock']:
    vx=a[f'val_{c}_z'].astype(float) if task=='state' else (a[f'val_{c}_next']-a[f'val_{c}_z']).astype(float);vy=targets(a[f'val_{c}_state'],a[f'val_{c}_physical_delta'],a[f'val_{c}_actions'])[task];preds=ridge_grid(tx,y,project(vx,u,band,k),scale)
    for target,ids in groups.items():
     alpha=float(hp[(hp.target==target)&(hp.band==band)&(hp.k==k)].alpha.iloc[0]);ai=int(np.where(ALPHAS==alpha)[0][0]);rmse=float(np.sqrt(np.mean(np.sum((preds[ai][:,ids]-vy[:,ids])**2,axis=1))));expected=float(published[(published.color==c)&(published.target==target)&(published.band==band)&(published.k==k)].euclidean_rmse.iloc[0]);assert abs(rmse-expected)<1e-5;parity.append(dict(condition=c,target=target,band=band,k=k,new_rmse=rmse,original_rmse=expected,absolute_difference=abs(rmse-expected)))
   for c,v in val.items():
    modes=['observed'] if task=='state' else ['observed','predicted']
    for mode in modes:
     vx=v['z'].astype(float) if task=='state' else v[mode+'_delta'].astype(float);vy=vtargets[c][task];preds=ridge_grid(tx,y,project(vx,u,band,k),scale)
     for target,ids in groups.items():
      if mode=='predicted' and target=='action':continue
      alpha=float(hp[(hp.target==target)&(hp.band==band)&(hp.k==k)].alpha.iloc[0]);ai=int(np.where(ALPHAS==alpha)[0][0]);err=np.mean((preds[ai][:,ids]-vy[:,ids])**2,axis=1);const=np.mean((vy[:,ids]-y[:,ids].mean(0))**2,axis=1);key=(c,mode,target,band,k);errors[key]=err;base[c,mode,target]=const
      masks={'all':np.ones(len(err),bool),'contact':v['contact'].astype(bool),'no_contact':~v['contact'].astype(bool),'moving':v['moving'].astype(bool),'nearly_stationary':~v['moving'].astype(bool)}
      for label,mask in masks.items():
       if not mask.any():continue
       for ep in episodes:
        keep=(v['episode']==ep)&mask
        if keep.any():per.append(dict(condition=c,mode=mode,target=target,band=band,k=k,stratum=label,trajectory=int(ep),n=int(keep.sum()),coordinate_squared_error_sum=float(err[keep].sum()),constant_squared_error_sum=float(const[keep].sum()),target_dimensions=len(ids)))
      sums=np.array([err[v['episode']==ep].sum() for ep in episodes]);ns=np.array([(v['episode']==ep).sum() for ep in episodes]);boot=np.sqrt(sums[draw].sum(1)/ns[draw].sum(1)*len(ids));lo,hi=np.percentile(boot,[2.5,97.5]);rows.append(dict(condition=c,mode=mode,target=target,band=band,k=k,dimensions=384 if band=='full' else k if band=='head' else 384-k,euclidean_rmse=float(np.sqrt(err.mean()*len(ids))),low=lo,high=hi,mse_vs_train_constant=float(err.mean()/const.mean()),alpha=alpha,windows=len(err),trajectories=15,train_state_variance_fraction=1. if band=='full' else float(power[:k].sum()/power.sum()) if band=='head' else float(power[k:].sum()/power.sum())))
 contrasts=[]
 for key,err in errors.items():
  c,mode,target,band,k=key
  if band=='full':continue
  full=errors[c,mode,target,'full',384];dim=len(next(g[target] for g in GROUPS.values() if target in g));ep=val[c]['episode'];s=np.array([err[ep==e].sum() for e in episodes]);f=np.array([full[ep==e].sum() for e in episodes]);ns=np.array([(ep==e).sum() for e in episodes]);delta=(np.sqrt(s[draw].sum(1)/ns[draw].sum(1)*dim)-np.sqrt(f[draw].sum(1)/ns[draw].sum(1)*dim));lo,hi=np.percentile(delta,[2.5,97.5]);contrasts.append(dict(condition=c,mode=mode,target=target,band=band,k=k,rmse_minus_full=float(np.sqrt(err.mean()*dim)-np.sqrt(full.mean()*dim)),low=lo,high=hi,trajectories=15))
 dyn=[]
 for c,v in val.items():
  real=v['observed_delta'].astype(float);pred=v['predicted_delta'].astype(float);error=pred-real
  for band,k in CONFIGS:
   yy=project(real,u,band,k);ee=project(error,u,band,k);zz=project(v['z']-z.mean(0),u,band,k);dyn.append(dict(condition=c,band=band,k=k,observed_transition_energy_fraction=float(np.sum(yy**2)/np.sum(real**2)),prediction_error_energy_fraction=float(np.sum(ee**2)/np.sum(error**2)),prediction_over_copy=float(np.sum(ee**2)/np.sum(yy**2)),centered_on_train_state_energy_fraction=float(np.sum(zz**2)/np.sum((v['z']-z.mean(0))**2))))
 pd.DataFrame(rows).to_csv(R/'readout_curves.csv',index=False);pd.DataFrame(contrasts).to_csv(R/'paired_band_contrasts.csv',index=False);pd.DataFrame(per).to_csv(R/'per_trajectory_errors.csv.gz',index=False,compression='gzip');pd.DataFrame(parity).to_csv(R/'original_probe_parity.csv',index=False);pd.DataFrame(dyn).to_csv(R/'band_dynamics.csv',index=False)
 np.savez_compressed(R/'errors_private.npz',**{'_'.join(map(str,k)):v for k,v in errors.items()})
 manifest=dict(sources={str(p):sha(p) for p in [source,OLD/'probe_hyperparameters.csv',OLD/'probe_manifest.json',OLD/'physical_action_probes.csv',OLD/'probes.py',Path(__file__)]},train_pairs=a['train_default_pairs'].tolist(),original_validation_pairs=a['val_default_pairs'].tolist(),checkpoint_sha256=ext['checkpoint_sha256'],basis='original256TRAIN/default state PCA, unchanged',ranks=KS,primary_rank=16,readout_hyperparameters=hp.to_dict(orient='records'),bootstrap_seed=20261247,bootstrap_draws=10000,bootstrap_unit='physical trajectory; conditional on fixed fitted encoder/PCA/probes',elapsed_seconds=time.time()-t)
 (R/'analysis_manifest.json').write_text(json.dumps(manifest,indent=2));print(pd.DataFrame(rows).query('target=="block_xy" and (band=="full" or (band=="head" and k==16))')[['condition','band','k','euclidean_rmse','low','high']].to_string(index=False));print('COMPLETE',time.time()-t)
if __name__=='__main__':main()
