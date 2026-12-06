"""Cache-only rank, appearance and matched physical readout diagnostics."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import json,csv,hashlib,gzip
import numpy as np
P=Path(__file__).resolve().parent;D=P.parent
MED=Path('/home/jinwoo/adajepa-point-maze/outputs/epochs20')
MAN=json.loads((D/'subspace_geometry_followup_2026-12-02/subspace_manifest.json').read_text())
HASH={};checks={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pin(p,expected=None):
 h=sha(p)
 if expected:assert h==expected
 HASH[str(p)]=h
 return h
def write(name,rows):
 if 'per_episode' in name:name+='.gz'
 opener=gzip.open if name.endswith('.gz') else open
 with opener(P/name,'wt') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def spectrum(cov):
 e=np.maximum(np.linalg.eigvalsh(cov),0);e=e[e>max(e.max()*1e-10,1e-20)];v=e.sum()
 return (float(np.exp(-sum((e/v)*np.log(e/v)))) if v else 0,float(v))
def cov(x):
 x=np.asarray(x,dtype=np.float64);x=x-x.mean(0);return x.T@x/len(x)
def partition(z):
 # z: colors x matched physical windows x features
 z=np.asarray(z,dtype=np.float64);grand=z.mean((0,1));state=z.mean(0);appearance=z-state[None]
 total=cov(z.reshape(-1,z.shape[-1]));within=appearance.reshape(-1,z.shape[-1]);a=within.T@within/len(within);s=cov(state)
 assert np.allclose(total,s+a,rtol=1e-8,atol=1e-8)
 ra,va=spectrum(a);rs,vs=spectrum(s);rt,vt=spectrum(total)
 return dict(pooled_rank=rt,between_window_rank=rs,appearance_rank=ra,pooled_variance=vt,between_window_variance=vs,appearance_variance=va,appearance_fraction=va/vt)
def ridge(x,y,project=None):
 mu=x.mean(0);scale=np.sqrt(np.mean((x-mu)**2));xc=(x-mu)/max(scale,1e-12)
 if project is None:project=np.eye(x.shape[1])
 a=xc@project;ym=y.mean(0);coef=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@(y-ym))
 return lambda q:((q-mu)/max(scale,1e-12))@project@coef+ym

def medium():
 import torch
 sp=Path('/home/jinwoo/adajepa-experiments/data_full/point_maze_medium/states.pth');pin(sp);states=torch.load(sp,map_location='cpu',weights_only=False).numpy()
 epochs=[];parts=[];probes=[];reference=None;inventory=[]
 for model in ['D0','D7','S0','S7','C0','C7']:
  files=sorted((MED/model/'geometry').glob('epoch_*.json'));inventory.append(dict(model=model,available_epochs=[int(p.stem.split('_')[-1]) for p in files]))
  for file in files:
   pin(file);pin(file.with_suffix('.npz'));meta=json.loads(file.read_text());ep=meta['epoch'];f=np.load(file.with_suffix('.npz'))
   raw=meta['colors']['default'];ident=list(zip(raw['source_episode_ids'],[a[1] for a in raw['episode_start_pairs']]))
   if reference is None:reference=ident
   assert ident==reference and len(set(i for i,t in ident))==256
   for color,v in meta['colors'].items():
    assert v['source_episode_ids']==raw['source_episode_ids'] and v['episode_start_pairs']==raw['episode_start_pairs']
    epochs.append(dict(model=model,epoch=ep,color=color,state_rank=v['state']['effective_rank'],state_variance=v['state']['covariance_trace'],temporal_observed_rank=v['observed_transition']['effective_rank'],temporal_predicted_rank=v['predicted_transition']['effective_rank'],prediction_mse=v['prediction_mse'],prediction_over_copy=v['prediction_over_copy']))
   z=np.stack([f[c+'_features'][0] for c in ['default','blue','green']]);parts.append(dict(model=model,epoch=ep,**partition(z)))
   if ep in [1,3,5,10,15,20]:
    ids=np.array([i for i,t in ident]);ts=np.array([t for i,t in ident]);y=states[ids,ts+10];future=states[ids,ts+15]
    perm=np.random.default_rng(20261206).permutation(len(ids));folds=np.array_split(perm,5)
    for fold,test in enumerate(folds):
     train=np.setdiff1d(np.arange(256),test);x=z[0];_,_,vt=np.linalg.svd(x[train]-x[train].mean(0),full_matrices=False)
     for subspace,proj in [('full',None),('top16',vt[:16].T)]:
      pred=ridge(x[train],y[train],proj)
      for color in ['default','blue','green']:
       features=f[color+'_features']
       for kind,index,target in [('current',0,y),('actual_future',1,future),('predicted_future',2,future)]:
        err=pred(features[index,test])-target[test]
        for j,idx in enumerate(test):probes.append(dict(model=model,epoch=ep,fold=fold,episode=int(ids[idx]),color=color,subspace=subspace,kind=kind,xy_sq=float(sum(err[j,:2]**2)),velocity_sq=float(sum(err[j,2:]**2))))
   f.close()
  print('Medium completed',model,flush=True)
 write('medium_epochs.csv',epochs);write('medium_appearance.csv',parts);write('medium_probe_per_episode.csv',probes)
 summaries=[]
 keys=['model','epoch','color','subspace','kind']
 groups={}
 for r in probes:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
 for key,rr in groups.items():summaries.append(dict(zip(keys,key),xy_rmse=float(np.sqrt(np.mean([r['xy_sq'] for r in rr]))),velocity_rmse=float(np.sqrt(np.mean([r['velocity_sq'] for r in rr]))),episodes=len(rr)))
 write('medium_probes.csv',summaries);(P/'epoch_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n');checks['medium_snapshots']=len(parts);checks['medium_matched_windows']=256

def pusht():
 summary=[];part=[];probe=[];ref=None
 old=list(csv.DictReader((D/'h3_magnitude_variance_2026-12-05/deployment_joined.csv').open()))
 for model in ['D6','D7','S0','S7','C0','C4','C5','C6','C7']:
  source=MAN['sources'][model];pin(source['path'],source['sha256']);f=np.load(source['path']);state=f['train_default_z'];train_rank,_=spectrum(cov(state))
  if all('train_'+c+'_z' in f.files for c in ['default','blue','green']):
   for c in ['blue','green']:assert np.array_equal(f['train_default_pairs'],f['train_'+c+'_pairs'])
   part.append(dict(model=model,**partition(np.stack([f['train_'+c+'_z'] for c in ['default','blue','green']]))))
  f.close()
  for color in ['default','redBlock']:
   actual=[];predicted=[]
   for start in range(15):
    suffix=f'{model}_h3_start_{start:03d}_{color}.npz';matches=[p for p in MAN['hashes'] if p.endswith('/'+suffix)];assert len(matches)==1
    path=matches[0];pin(path,MAN['hashes'][path]);a=np.load(path);actual.append(a['y'][:,:384].astype(float)*np.sqrt(384));predicted.append(a['p'][:,:384].astype(float)*np.sqrt(384));a.close()
   actual=np.array(actual);predicted=np.array(predicted)
   components={}
   for name,z in [('actual',actual),('predicted',predicted)]:
    mean=z.mean(1);centered=z-mean[:,None];flat=centered.reshape(-1,384);within=flat.T@flat/len(flat);between=cov(mean);total=cov(z.reshape(-1,384));assert np.allclose(total,within+between,rtol=1e-8,atol=1e-8)
    components.update({name+'_state_endpoint_rank':spectrum(total)[0],name+'_pooled_action_rank':spectrum(within)[0],name+'_mean_local_action_rank':float(np.mean([spectrum(cov(x))[0] for x in z])),name+'_action_variance':float(np.trace(within)),name+'_between_history_variance':float(np.trace(between))})
   o=next(r for r in old if r['model']==model and r['color']==color)
   assert abs(components['actual_mean_local_action_rank']-float(o['actual_response_erank']))<1e-6
   summary.append(dict(model=model,color=color,train_state_rank=train_rank,**components,response_cosine=float(o['cosine']),response_nse=float(o['response_nse']),success_seed100_pct=float(o['success_seed100_pct'])))
  if model not in ['D6','D7','C6','C7']:continue
  source=MAN['physical_probe_sources'][model];pin(source['path'],source['sha256']);f=np.load(source['path']);x=f['train_z'].astype(float);physical=f['train_physical_state'];y=np.c_[physical[:,:2],np.sin(physical[:,2]),np.cos(physical[:,2])]
  identity={k:f[k].copy() for k in ['train_episode','train_transition','train_physical_state']+[c+'_'+k for c in ['default','redBlock','snp1','snp5','L'] for k in ['episode','transition','physical_state']]}
  if ref is None:ref=identity
  else:
   for k,v in identity.items():assert np.array_equal(v,ref[k]),k
  assert not set(f['train_episode'])&set(f['default_episode'])
  _,_,vt=np.linalg.svd(x-x.mean(0),full_matrices=False)
  for subspace,project in [('full',None),('top16',vt[:16].T),('tail_after16',vt[16:].T)]:
   decode=ridge(x,y,project)
   for color in ['default','redBlock','snp1','snp5','L']:
    pred=decode(f[color+'_z']);truth=f[color+'_physical_state'];sq=np.sum((pred[:,:2]-truth[:,:2])**2,1);angle=(np.arctan2(pred[:,2],pred[:,3])-truth[:,2]+np.pi)%(2*np.pi)-np.pi
    for ep in np.unique(f[color+'_episode']):
     ix=f[color+'_episode']==ep;probe.append(dict(model=model,color=color,subspace=subspace,episode=int(ep),xy_mse=float(np.mean(sq[ix])),angle_mse=float(np.mean(angle[ix]**2)),windows=int(ix.sum())))
  f.close()
  print('PushT completed',model,flush=True)
 write('pusht_state_action_rank.csv',summary);write('pusht_appearance.csv',part);write('pusht_probe_per_episode.csv',probe)
 groups={};summaries=[]
 for r in probe:groups.setdefault((r['model'],r['color'],r['subspace']),[]).append(r)
 for key,rr in groups.items():summaries.append(dict(model=key[0],color=key[1],subspace=key[2],xy_rmse=float(np.sqrt(np.average([r['xy_mse'] for r in rr],weights=[r['windows'] for r in rr]))),angle_rmse_rad=float(np.sqrt(np.average([r['angle_mse'] for r in rr],weights=[r['windows'] for r in rr]))),episodes=len(rr)))
 write('pusht_probes.csv',summaries)
 contrasts=[];rng=np.random.default_rng(20261206)
 for direct,residual in [('D6','D7'),('C6','C7')]:
  for color in ['default','redBlock','snp1','snp5','L']:
   a=sorted(groups[(direct,color,'full')],key=lambda r:r['episode']);bb=sorted(groups[(residual,color,'full')],key=lambda r:r['episode']);assert [r['episode'] for r in a]==[r['episode'] for r in bb]
   assert len({r['windows'] for r in a+bb})==1
   a=np.array([r['xy_mse'] for r in a]);bb=np.array([r['xy_mse'] for r in bb]);ix=rng.integers(0,len(a),(10000,len(a)));delta=np.sqrt(bb[ix].mean(1))-np.sqrt(a[ix].mean(1));ci=np.quantile(delta,[.025,.975])
   contrasts.append(dict(direct=direct,residual=residual,color=color,metric='full_block_xy_rmse_residual_minus_direct',difference=float(np.sqrt(bb.mean())-np.sqrt(a.mean())),ci_low=float(ci[0]),ci_high=float(ci[1]),episodes=len(a)))
 write('pusht_paired_contrasts.csv',contrasts);checks['action_covariance_decompositions']=36;checks['probe_models_matched']=4
if __name__=='__main__':
 medium();pusht();pin(__file__);(P/'manifest.json').write_text(json.dumps(dict(input_hashes=HASH,protocol_sha256=sha(P/'PROTOCOL.md'),checks=checks,new_training=False,new_inference=False),indent=2)+'\n');print('DONE',checks)
