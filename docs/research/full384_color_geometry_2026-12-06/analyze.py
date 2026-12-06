"""Frozen-cache geometry, grouped calibration and TRAIN-only canonicalization."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import csv,json,hashlib,itertools,time
import numpy as np
from scipy.spatial.distance import pdist,squareform,cdist
from scipy.stats import spearmanr,pearsonr
from scipy.optimize import linear_sum_assignment
P=Path(__file__).resolve().parent;D=P.parent
SVD_FALLBACKS=[]
def stable_svd(x):
 try:return np.linalg.svd(x,full_matrices=False)
 except np.linalg.LinAlgError:
  from scipy.linalg import svd
  result=svd(x,full_matrices=False,lapack_driver='gesvd');u,s,v=result
  assert np.allclose((u*s)@v,x,atol=1e-9,rtol=1e-8)
  SVD_FALLBACKS.append(dict(shape=list(x.shape),reason='gesdd convergence failure; gesvd reconstruction verified'))
  return result
COLORS=('default','blue','green','redBlock');METHODS=('identity','translation','isotropic','similarity','ridge_affine')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(f,rows):
 with (P/f).open('w') as out:w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def radius(x):return float(np.sqrt(np.mean(np.sum((x-x.mean(0))**2,1))))
def spectrum(x):
 c=x-x.mean(0);cov=c.T@c/len(c);ev,vec=np.linalg.eigh(cov);ev=np.maximum(ev[::-1],0);return cov,ev,vec[:,::-1]
def fit(x,y,method):
 d=x.shape[1];mx=x.mean(0);my=y.mean(0);xx=x-mx;yy=y-my;alpha=1.
 if method=='identity':return np.eye(d),np.zeros(d),1.
 if method=='translation':w=np.eye(d)
 elif method=='isotropic':alpha=max(0.,float(np.sum(xx*yy)/np.sum(xx**2)));w=alpha*np.eye(d)
 elif method=='similarity':
  u,s,v=stable_svd(xx.T@yy);alpha=max(0.,float(s.sum()/np.sum(xx**2)));w=alpha*u@v
 elif method=='ridge_affine':w=np.linalg.solve(xx.T@xx+np.eye(d),xx.T@yy)
 else:raise ValueError(method)
 return w,my-mx@w,alpha

def errors(pred,y):
 energy=np.mean(np.sum((pred-y)**2,1));var=radius(y)**2
 return dict(nrmse=float(np.sqrt(energy)),residual_variance_ratio=float(energy/var),explained_fraction=float(1-energy/var))
def distance_stats(dx,dy):
 slope=float(dx@dy/(dx@dx));return dict(distance_pearson=float(pearsonr(dx,dy).statistic),distance_spearman=float(spearmanr(dx,dy).statistic),distance_slope=slope,distance_scale_residual=float(np.sqrt(np.sum((dy-slope*dx)**2)/np.sum(dy**2))))
def shape(x,y):
 cx,ex,vx=spectrum(x);cy,ey,vy=spectrum(y);px=ex/ex.sum();py=ey/ey.sum();r=dict(cov_shape_fro=float(np.linalg.norm(cx/ex.sum()-cy/ey.sum())),spectrum_L1=float(np.sum(abs(px-py))))
 for k in ((1,2) if x.shape[1]==3 else (3,16)):
  r['subspace_overlap_k'+str(k)]=float(np.linalg.norm(vx[:,:k].T@vy[:,:k])**2/k)
 return r

def temporal(x,y):
 norms=np.linalg.norm(x,axis=1)*np.linalg.norm(y,axis=1);ok=norms>1e-12
 return dict(cosine=float(np.mean(np.sum(x*y,1)[ok]/norms[ok])),relative_mse=float(np.sum((x-y)**2)/np.sum(y*y)),rms_ratio=float(np.sqrt(np.sum(x*x)/np.sum(y*y))))

def bootstrap(x,y,episodes,draws=500):
 rng=np.random.default_rng(20261206);eps=np.unique(episodes);groups={e:np.where(episodes==e)[0] for e in eps};dx=squareform(pdist(x));dy=squareform(pdist(y));out=[]
 for _ in range(draws):
  ids=np.concatenate([groups[e] for e in rng.choice(eps,len(eps),replace=True)]);i,j=np.triu_indices(len(ids),1);ok=ids[i]!=ids[j];ix,jx=ids[i[ok]],ids[j[ok]]
  r=distance_stats(dx[ix,jx],dy[ix,jx]);r['radius_ratio']=radius(y[ids])/radius(x[ids]);out.append(r)
 return {k:np.quantile([r[k] for r in out],[.025,.975]).tolist() for k in out[0]}

def main():
 started=time.time();old=D/'four_color_pca_2026-12-04';manifest=json.loads((old/'manifest.json').read_text());published=list(csv.DictReader((old/'metrics.csv').open()));pts=list(csv.DictReader((old/'projected_points.csv').open()));cpmeta=json.loads((D/'subspace_geometry_followup_2026-12-02/subspace_manifest.json').read_text())['checkpoints']
 stats=[];centroids=[];spectra=[];pairs=[];cal=[];foldrows=[];canon=[];dyn=[];audit=[];hashes={};foldids=[];norms=[];refids={};data_for_plot={};checks=dict(max_coordinate_error=0.,max_metric_error=0.,matched_rows=0,checkpoint_hashes_verified=0)
 for model in ('D7','S7','C7'):
  src=manifest['sources'][model];assert sha(src['path'])==src['sha256'];hashes[src['path']]=src['sha256'];a=dict(np.load(src['path']));checkpoint=cpmeta[model];assert sha(checkpoint['path'])==checkpoint['sha256'];checks['checkpoint_hashes_verified']+=1
  for split,colors in [('train',COLORS[:3]),('val',COLORS)]:
   ids=a[f'{split}_default_pairs']
   if split in refids:assert np.array_equal(ids,refids[split])
   refids[split]=ids.copy()
   for color in colors:
    for suffix in ('pairs','state','next_state','actions','physical_delta'):
     assert np.array_equal(a[f'{split}_{color}_{suffix}'],a[f'{split}_default_{suffix}'])
    assert a[f'{split}_{color}_z'].shape==(len(ids),384);checks['matched_rows']+=len(ids)
  ids=a['val_default_pairs'];episodes=ids[:,0];assert len(ids)==128 and len(np.unique(episodes))==21
  eps=np.unique(episodes);np.random.default_rng(20261206).shuffle(eps);folds=[np.isin(episodes,g) for g in np.array_split(eps,5)]
  for f,mask in enumerate(folds):
   for i in np.where(mask)[0]:foldids.append(dict(model=model,pair_id=int(i),episode=int(episodes[i]),frame=int(ids[i,1]),fold=f))
  train=np.concatenate([a[f'train_{c}_z'].astype(float) for c in COLORS[:3]]);mean=train.mean(0);_,sv,v=np.linalg.svd(train-mean,full_matrices=False)
  for j in range(3):
   if v[j,np.argmax(abs(v[j]))]<0:v[j]*=-1
  scale=radius(a['train_default_z'].astype(float));var3=float(np.sum(sv[:3]**2)/np.sum(sv**2));norms.append(dict(model=model,full_train_default_radius=scale,pooled_train_top3_fraction=var3,train_windows_per_color=256,val_windows=128,val_trajectories=21))
  for dim in (3,384):
   project=v[:3].T if dim==3 else np.eye(384)
   val={c:(a[f'val_{c}_z'].astype(float)-mean)@project/scale for c in COLORS};tr={c:(a[f'train_{c}_z'].astype(float)-mean)@project/scale for c in COLORS[:3]}
   delta={c:(a[f'val_{c}_next'].astype(float)-a[f'val_{c}_z'].astype(float))@project/scale for c in COLORS}
   if dim==3:
    for c in COLORS:
     rr=sorted([r for r in pts if r['model']==model and r['color']==c],key=lambda r:int(r['pair_id']));expected=np.array([[float(r[k]) for k in ('pc1','pc2','pc3')] for r in rr]);err=float(np.max(abs(val[c]-expected)));checks['max_coordinate_error']=max(checks['max_coordinate_error'],err);assert err<1e-7
   for c,x in val.items():
    cv,ev,vec=spectrum(x);q=ev/ev.sum();good=q>1e-12;r=dict(model=model,dimension=dim,color=c,centered_radius=radius(x),cov_trace=float(ev.sum()),top1_fraction=float(q[0]),participation_ratio=float(1/np.sum(q*q)),entropy_rank=float(np.exp(-np.sum(q[good]*np.log(q[good])))),numerical_rank=int(np.sum(ev>max(ev[0]*1e-10,1e-16))),centroid_norm=float(np.linalg.norm(x.mean(0))))
    assert np.isclose(r['centered_radius']**2,r['cov_trace']);stats.append(r)
    for j,value in enumerate(x.mean(0)):centroids.append(dict(model=model,dimension=dim,color=c,coordinate=j,value=float(value)))
    for j,e in enumerate(ev):spectra.append(dict(model=model,dimension=dim,color=c,index=j+1,eigenvalue=float(e),fraction=float(q[j])))
   for ca,cb in itertools.combinations(COLORS,2):
    x,y=val[ca],val[cb];dx,dy=pdist(x),pdist(y);r=dict(model=model,dimension=dim,color_a=ca,color_b=cb,states=128,trajectories=21,pairs=8128,radius_ratio=radius(y)/radius(x),paired_rms=float(np.sqrt(np.mean(np.sum((y-x)**2,1)))),centroid_shift=float(np.linalg.norm(y.mean(0)-x.mean(0))),**distance_stats(dx,dy),**shape(x,y))
    XX=squareform(dx);YY=squareform(dy);np.fill_diagonal(XX,np.inf);np.fill_diagonal(YY,np.inf);nnx=np.argsort(XX,axis=1,kind='stable')[:,:5];nny=np.argsort(YY,axis=1,kind='stable')[:,:5];r['knn5_overlap']=float(np.mean([len(set(i)&set(j))/5 for i,j in zip(nnx,nny)]))
    perm=np.random.default_rng(20261207).permutation(len(y));r['shuffled_distance_spearman']=float(spearmanr(dx,pdist(y[perm])).statistic)
    ci=bootstrap(x,y,episodes)
    for key,interval in ci.items():r[key+'_low'],r[key+'_high']=interval
    prev=next(t for t in published if t['model']==model and int(t['k'])==dim and t['color_a']==ca and t['color_b']==cb)
    dist=cdist(x,y,'sqeuclidean');ii,jj=linear_sum_assignment(dist);w2=float(np.sqrt(np.maximum(0,dist[ii,jj].mean())))
    for new,key in [(r['paired_rms'],'paired_rms_over_full_train_default_radius'),(r['centroid_shift'],'centroid_shift_over_full_train_default_radius'),(w2,'w2_over_full_train_default_radius')]:
     error=abs(new-float(prev[key]));checks['max_metric_error']=max(checks['max_metric_error'],error);assert error<1e-7
    pairs.append(r)
    base=dict(model=model,dimension=dim,color_a=ca,color_b=cb)
    for method in METHODS:
     w,b,alpha=fit(x,y,method);cal.append(base|dict(method=method,evaluation='same_sample',alpha=alpha,**errors(x@w+b,y)))
     for shuffled in (False,True):
      pred=np.zeros_like(y);dp=np.zeros_like(y);alphas=[]
      for f,mask in enumerate(folds):
       xx,yy=x[~mask],y[~mask]
       if shuffled:yy=yy[np.random.default_rng(20261208+f).permutation(len(yy))]
       w,b,alpha=fit(xx,yy,method);pred[mask]=x[mask]@w+b;alphas.append(alpha)
       foldrows.append(base|dict(method=method,shuffled=shuffled,fold=f,calibration_states=int((~mask).sum()),test_states=int(mask.sum()),alpha=alpha,**errors(pred[mask],y[mask])))
       if ca=='default' and cb=='redBlock':dp[mask]=delta[ca][mask]@w
      cal.append(base|dict(method=method,evaluation='oracle_cv_shuffled' if shuffled else 'oracle_cv',alpha=float(np.mean(alphas)),**errors(pred,y)))
      if ca=='default' and cb=='redBlock' and not shuffled:dyn.append(dict(model=model,dimension=dim,procedure='oracle_cv_default_to_red',method=method,**temporal(dp,delta[cb])))
    if ca=='default' and cb=='redBlock':data_for_plot[f'{model}_{dim}']=dict(dx=dx,dy=dy)
    print(model,dim,ca,cb,flush=True)
   # Paired TRAIN canonicalization: map each known color to default, no Red data.
   tx=np.concatenate(list(tr.values()));ty=np.tile(tr['default'],(3,1))
   for method in ('identity','translation','isotropic','ridge_affine'):
    w,b,alpha=fit(tx,ty,method)
    for color in COLORS:canon.append(dict(model=model,dimension=dim,method=method,input_color=color,target_color='default',alpha=alpha,**errors(val[color]@w+b,val['default'])))
    dyn.append(dict(model=model,dimension=dim,procedure='train_canonical_red_to_default',method=method,**temporal(delta['redBlock']@w,delta['default'])))
   for c in COLORS:
    pred=(a[f'val_{c}_pred'].astype(float)-mean)@project/scale;target=(a[f'val_{c}_next'].astype(float)-mean)@project/scale
    audit.append(dict(model=model,dimension=dim,color=c,visual_Q=float(np.sum((pred-target)**2)/np.sum(delta[c]**2)),observed_delta_rms=float(np.sqrt(np.mean(np.sum(delta[c]**2,1))))))
  print('MODEL COMPLETE',model,flush=True)
 for f,rr in [('dispersion.csv',stats),('centroids.csv',centroids),('spectra.csv',spectra),('calibration.csv',cal),('calibration_folds.csv',foldrows),('train_transfer.csv',canon),('temporal_consistency.csv',dyn),('cached_prediction.csv',audit),('folds.csv',foldids),('normalizers.csv',norms)]:write(f,rr)
 # Union headers:3D/full use distinct predeclared subspace sizes.
 keys=list(dict.fromkeys(k for r in pairs for k in r))
 with (P/'geometry_pairs.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(pairs)
 # Only derived pairwise distances (not weights/private feature arrays) for figures.
 for name,data in data_for_plot.items():
  write('distances_'+name+'.csv',[dict(default=float(x),red=float(y)) for x,y in zip(data['dx'],data['dy'])])
 for p in [old/'manifest.json',old/'metrics.csv',old/'projected_points.csv',P/'PROTOCOL.md',Path('/home/jinwoo/adajepa-visual-robustness/reports/training_geometry_20261202/analyze.py'),Path('/home/jinwoo/adajepa-two-track/datasets/pusht_dset.py'),Path('/home/jinwoo/adajepa-experiments/data_full/pusht_noise/diagnostic_val_colors_manifest.json')]:hashes[str(p)]=sha(p)
 checks.update(sources=3,matched_validation_states=128,validation_trajectories=21,metric_rows_reproduced=36,raw_images_in_cache=False,pixel_reencoding_performed=False,seconds=time.time()-started,svd_fallbacks=SVD_FALLBACKS)
 (P/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
 (P/'manifest.json').write_text(json.dumps(dict(entry_head='4b945b1849933d7298204e50dfdba8e946fe55fe',sources=manifest['sources'],hashes=hashes,checkpoints={m:cpmeta[m] for m in ('D7','S7','C7')},cohort='256TRAIN physical windows per color,128VAL windows/21 trajectories; original joint seed0epoch5',bootstrap_seed=20261206,bootstrap_draws=500,calibration_folds=5,ridge_lambda=1,normalizer='full384 TRAIN/default RMS radius',cache_path='FixedColorPushTDataset uses stored paired color videos; no legacy _set_state render cache consumed',pixel_limitation='No raw images in feature cache. Manifest and loader provenance checked; no new pixel extraction or encoding.',analysis_sha256=sha(__file__),new_inference_training_or_deployment=False),indent=2)+'\n')
 print('COMPLETE',checks)
if __name__=='__main__':main()
