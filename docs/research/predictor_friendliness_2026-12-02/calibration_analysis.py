"""Post-hoc red calibration: grouped, disjoint trajectories; CPU/cached features only."""
from pathlib import Path
import json,hashlib,time
import numpy as np,pandas as pd,torch
from scipy.stats import spearmanr
R=Path(__file__).resolve().parent;P=R.parent/'mechanism_analysis_20261202_v1';ALPHAS=np.array([1e-4,.001,.01,.1,1.,10.,100.,1000.,10000.]);GROUPS={'block_xy':[0,1],'angle_sincos':[2,3],'agent_xy':[4,5]};MODELS=['S7','C7']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,default=lambda z:z.tolist() if isinstance(z,np.ndarray) else float(z)))
def split_groups(episodes,seed):return [np.isin(episodes,e) for e in np.array_split(np.random.default_rng(seed).permutation(np.unique(episodes)),3)]
def fit(x,y,alpha):
 xm=x.mean(0);ym=y.mean(0);sc=max(float(np.sqrt(np.var(x,axis=0).mean())),1e-8);z=(x-xm)/sc;w=z.T@np.linalg.solve(z@z.T+alpha*np.eye(len(z)),y-ym);return xm,sc,ym,w

def predict(x,f):xm,sc,ym,w=f;return ((x-xm)/sc)@w+ym

def ridge_grid(x,y,v):
 xm=x.mean(0);ym=y.mean(0);sc=max(float(np.sqrt(np.var(x,0).mean())),1e-8);z=(x-xm)/sc;u,s=np.linalg.eigh(z@z.T);u=np.maximum(u,0);left=((v-xm)/sc)@z.T@s;right=s.T@(y-ym);return np.stack([left@(right/(u[:,None]+a))+ym for a in ALPHAS])

def select(x,y,ep,seed,groups,global_output_scale=False):
 scores=[]
 for held in split_groups(ep,seed):
  pred=ridge_grid(x[~held],y[~held],x[held]);scale=max(float(np.sqrt(np.var(y[~held],0).mean())),1e-8) if global_output_scale else y[~held].std(0).clip(1e-6);scores.append(np.mean(((pred-y[held])/scale)**2,axis=1))
 score=np.mean(scores,0);choice={g:float(ALPHAS[np.argmin(score[:,ids].mean(1))]) for g,ids in groups.items()};return choice,{g:score[:,ids].mean(1).tolist() for g,ids in groups.items()}

def rigid(x,y):
 xm=x.mean(0);ym=y.mean(0);u,s,vt=np.linalg.svd((x-xm).T@(y-ym),full_matrices=True);rot=u@vt;return xm,ym,rot,int((s>s[0]*1e-10).sum())
def angle_distances(x):
 d=x[:,None]-x[None,:];return abs(np.arctan2(np.sin(d),np.cos(d)))
def distances(x):return np.maximum(0.,np.sum(x*x,1)[:,None]+np.sum(x*x,1)[None,:]-2*x@x.T)
def main():
 t=time.time();torch.set_num_threads(2);old=json.loads((P/'P2_manifest.json').read_text());published=pd.read_csv(P/'P2_topk_physical.csv');states={};hashes={};manifest={'protocol':'diagnostic-red-calibration-v1','seed':20261240,'alphas':ALPHAS.tolist(),'sources':{},'folds':{},'hyperparameters':[],'code_sha256':sha(__file__),'no_gpu_or_world_model_training':True};rows=[];correspond=[];ranks=[];maps={};parity=[];ortherr=0
 for path,digest in old['data'].items():
  assert sha(path)==digest;split=Path(path).parent.name;states[split]=torch.load(path,map_location='cpu',weights_only=False).numpy();hashes[path]=digest
 for m in MODELS:
  path=old['sources'][m]['path'];assert sha(path)==old['sources'][m]['sha256'];a=dict(np.load(path));hashes[path]=sha(path);tz=a['train_default_z'].astype(float);zd=a['val_default_z'].astype(float);zr=a['val_redBlock_z'].astype(float);pairs=a['val_default_pairs'];assert np.array_equal(pairs,a['val_redBlock_pairs']);eps=pairs[:,0];tp=a['train_default_pairs'];tr=states['train'][tp[:,0],tp[:,1]+10];vs=states['val'][pairs[:,0],pairs[:,1]+10];np.testing.assert_allclose(tr[:,2:5],a['train_default_state']);np.testing.assert_allclose(vs[:,2:5],a['val_redBlock_state'])
  ty=np.c_[tr[:,2:4],np.sin(tr[:,4]),np.cos(tr[:,4]),tr[:,:2]].astype(float);vy=np.c_[vs[:,2:4],np.sin(vs[:,4]),np.cos(vs[:,4]),vs[:,:2]].astype(float);radius2=np.var(tz,0).sum();base={};manifest['folds'][m]={'train_default_pairs':tp.tolist(),'validation_pairs':pairs.tolist(),'episode_id_namespace':'train and val are separate state-array split namespaces','outer':[]}
  for group,ids in GROUPS.items():
   orig=published[(published.model==m)&(published.k=='full')&(published.target==group)];alpha=float(orig.alpha.iloc[0]);assert orig.alpha.nunique()==1;base[group]=fit(tz,ty[:,ids],alpha)
   for c,x in [('default',zd),('redBlock',zr)]:
    e=float(np.sqrt(np.mean(np.sum((predict(x,base[group])-vy[:,ids])**2,1))));expected=float(orig[orig.color==c].euclidean_rmse.iloc[0]);parity.append(dict(model=m,color=c,target=group,new=e,published=expected,absolute_difference=abs(e-expected)));assert abs(e-expected)<.002
  for fi,test in enumerate(split_groups(eps,20261240)):
   cal=~test;innerseed=20261241+fi;assert not set(eps[cal])&set(eps[test]);foldinfo={'fold':fi,'calibration_trajectories':np.unique(eps[cal]).tolist(),'test_trajectories':np.unique(eps[test]).tolist(),'calibration_pairs':pairs[cal].tolist(),'test_pairs':pairs[test].tolist(),'inner_validation_trajectories':[np.unique(eps[cal][v]).tolist() for v in split_groups(eps[cal],innerseed)]};manifest['folds'][m]['outer'].append(foldinfo)
   dc,dscore=select(zd[cal],vy[cal],eps[cal],innerseed,GROUPS);rc,rscore=select(zr[cal],vy[cal],eps[cal],innerseed,GROUPS);ac,ascore=select(zr[cal],zd[cal],eps[cal],innerseed,{'embedding':list(range(384))},True)
   xm,ym,rot,rank=rigid(zr[cal],zd[cal]);af=fit(zr[cal],zd[cal],ac['embedding']);mapped={'default':zd[test],'raw_red':zr[test],'translation_red':zr[test]-xm+ym,'orthogonal_red':(zr[test]-xm)@rot+ym,'affine_red':predict(zr[test],af)}
   rawdist=distances(zr[test]);ortherr=max(ortherr,float(np.max(abs(rawdist-distances(mapped['orthogonal_red'])))/max(1.,rawdist.max())));assert ortherr<1e-8
   maps[f'{m}_f{fi}_rotation']=rot;maps[f'{m}_f{fi}_redmean']=xm;maps[f'{m}_f{fi}_defaultmean']=ym;maps[f'{m}_f{fi}_affinecoef']=af[3]
   manifest['hyperparameters'].append({'model':m,'fold':fi,'cal_default_readout':dc,'cal_red_readout':rc,'affine_alpha':ac['embedding'],'scores_default':dscore,'scores_red':rscore,'scores_affine':ascore,'procrustes_cross_covariance_rank':rank,'calibration_windows':int(cal.sum()),'test_windows':int(test.sum()),'train_default_radius':float(np.sqrt(radius2))})
   preds={method:{g:predict(z,base[g]) for g in GROUPS} for method,z in mapped.items()}
   for source,ztrain,params in [('cal_default',zd,dc),('cal_red',zr,rc)]:
    fs={g:fit(ztrain[cal],vy[cal][:,ids],params[g]) for g,ids in GROUPS.items()}
    for dest,x in ([('default',zd[test]),('red',zr[test])] if source=='cal_default' else [('red',zr[test])]):preds[source+'_to_'+dest]={g:predict(x,f) for g,f in fs.items()}
   for method,outputs in preds.items():
    for group,ids in GROUPS.items():
     errors=np.sum((outputs[group]-vy[test][:,ids])**2,1);baseline=np.sum((vy[test][:,ids]-ty[:,ids].mean(0))**2,1);angles=np.rad2deg(abs(np.arctan2(np.sin(np.arctan2(outputs[group][:,0],outputs[group][:,1])-vs[test,4]),np.cos(np.arctan2(outputs[group][:,0],outputs[group][:,1])-vs[test,4])))) if group=='angle_sincos' else np.full(test.sum(),np.nan)
     for i,(ep,st) in enumerate(pairs[test]):rows.append(dict(model=m,fold=fi,trajectory=int(ep),window_start=int(st),method=method,target=group,squared_error=errors[i],constant_squared_error=baseline[i],angle_abs_error_deg=angles[i]))
   for method,z in mapped.items():
    if method=='default':continue
    err=np.sum((z-zd[test])**2,1)/radius2
    for i,(ep,st) in enumerate(pairs[test]):correspond.append(dict(model=m,fold=fi,trajectory=int(ep),window_start=int(st),method=method,normalized_squared_correspondence_error=err[i]))
   physical={'agent_xy':distances(vs[test,:2]),'block_xy':distances(vs[test,2:4]),'block_angle':angle_distances(vs[test,4])}
   physical['combined']=physical['agent_xy']/400+physical['block_xy']/400+(physical['block_angle']/(np.pi/9))**2;physical['default_latent_distance']=distances(zd[test]);tep=eps[test]
   for method,z in mapped.items():
    ds=distances(z)
    for target,td in physical.items():
     for i,(ep,st) in enumerate(pairs[test]):
      keep=tep!=ep;score=float(spearmanr(ds[i,keep],td[i,keep]).statistic);ranks.append(dict(model=m,fold=fi,trajectory=int(ep),window_start=int(st),method=method,target=target,neighbors=int(keep.sum()),spearman=score))
   print(m,'fold',fi,'completed',round(time.time()-t,1),flush=True)
 pd.DataFrame(rows).to_csv(R/'calibration_errors.csv',index=False);pd.DataFrame(correspond).to_csv(R/'correspondence_errors.csv',index=False);pd.DataFrame(ranks).to_csv(R/'query_distance_rankings.csv',index=False);pd.DataFrame(parity).to_csv(R/'reused_probe_parity.csv',index=False);np.savez_compressed(R/'calibration_maps_private.npz',**maps);manifest['sources']=hashes;manifest['source_manifest_sha256']=sha(P/'P2_manifest.json');manifest['checkpoints']={m:v for m,v in json.loads((R.parent/'subspace_geometry_followup_20261202/subspace_manifest.json').read_text())['checkpoints'].items() if m in MODELS};manifest['elapsed_seconds']=time.time()-t;manifest['orthogonal_pairwise_distance_relative_error_max']=ortherr;save(R/'calibration_manifest.json',manifest);print('COMPLETE',round(time.time()-t,1),flush=True)
if __name__=='__main__':main()
