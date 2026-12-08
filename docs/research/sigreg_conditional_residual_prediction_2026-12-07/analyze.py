import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='2'
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
from omegaconf import OmegaConf
from metrics import terms,summarize,match,bootstats
P=Path(__file__).resolve().parent;OLD=P.parent/'residual_collapse_recovery_2026-12-07'
ROOT=Path('/home/jinwoo/adajepa-two-track');BASE=ROOT/'two_track_outputs/seed0_a5500/factorial16';CACHE=BASE/'robustness_suite_20261201/analysis'
pins={};checks=[];configs={};reference=None;agg=[];per=[];contrasts=[];paired=[];data={};boots={}
oldmanifest=json.loads((OLD/'manifest.json').read_text())
def pin(path,previous=False):
 p=Path(path);h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
 v=h.hexdigest();pins[str(p)]=v
 if previous:assert oldmanifest['files'][str(p)]==v,str(p)
 return v

def write(name,rows):
 with (P/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
prior={(r['model'],r['color']):r for r in csv.DictReader((OLD/'state_temporal.csv').open())};pin(OLD/'state_temporal.csv');pin(OLD/'manifest.json')
success={(r['model'],r['color']):r for r in csv.DictReader((OLD/'deployment.csv').open())};pin(OLD/'deployment.csv')
idx=np.random.default_rng(20261207).integers(0,15,(2000,15))
names=['D4','D5','D6','D7','C4','C5','C6','C7']
for name in names:
 folder=CACHE/name;pin(folder/'features.npz',True);pin(folder/'complete.json',True)
 marker=json.loads((folder/'complete.json').read_text());assert not marker['smoke']
 cp=BASE/name/'checkpoints/model_5.pth';digest=pin(cp,True);assert marker['checkpoint_sha256']==digest
 cfg=OmegaConf.load(BASE/name/'hydra.yaml');pin(BASE/name/'hydra.yaml')
 selection=json.loads((BASE/name/'selection.json').read_text());pin(BASE/name/'selection.json')
 assert selection['checkpoint_metrics']['5']['checkpoint_epoch']==5 and selection['checkpoint_metrics']['5']['sha256']==digest
 expected='residual' if int(name[1])%2 else 'direct';inv=.1 if int(name[1])>=6 else 0.
 assert cfg.model.forward_mode==expected and cfg.training.seed==0 and cfg.training.epochs>=5
 assert cfg.training.factorial_sigreg_weight==.01 and cfg.training.factorial_inverse_weight==inv
 assert cfg.num_hist==3 and cfg.num_pred==1 and cfg.frameskip==5 and cfg.concat_dim==1
 assert cfg.training.color_pair_mode==('default_only' if name[0]=='D' else 'cross_window_random')
 configs[name]={k:OmegaConf.to_container(cfg[k],resolve=True) for k in ('training','model','encoder','predictor','action_encoder','proprio_encoder')}
 f=np.load(folder/'features.npz')
 for color in ('default','redBlock'):
  d={k[len(color)+1:]:v for k,v in f.items() if k.startswith(color+'_')}
  if reference is None:reference=d
  match(d,reference);assert len(d['z'])==270 and d['z'].shape[1]==384 and len(np.unique(d['episode']))==15
  z,y,err,copy,parity=terms(d);m=summarize(z,y,err,copy)
  oldq=float(prior[name,color]['Q']);assert np.isclose(m['Q'],oldq,rtol=2e-6,atol=1e-8),(name,color,m['Q'],oldq)
  outcome=success[name,color];path=Path(outcome['path'])
  for file in ('complete.json','logs.json','per_iter_logs.json'):pin(path/file,True)
  identity=dict(model=name,condition=color,training_seed=0,epoch=5,checkpoint=str(cp),checkpoint_sha256=digest,cohort='270windows_15trajectories_exact_pose_v4',protocol='frozen_joint_visual_next_endpoint_H1',history=3,frameskip=5,dimensions=384)
  agg.append(dict(**identity,n_windows=270,n_trajectories=15,**m,minimum_window_copy_MSE=float(copy.min()/384),success_seed100_pct=float(outcome['success_pct']),prior_Q=oldq,Q_reproduction_abs_difference=abs(m['Q']-oldq),endpoint_vs_delta_max_sqerror_difference=parity))
  data[name,color]=(z,y,err,copy,d);boots[name,color]=bootstats(y,err,copy,d['episode'],idx)
  for ep in np.unique(d['episode']):
   mask=d['episode']==ep;sub=summarize(z[mask],y[mask],err[mask],copy[mask])
   per.append(dict(**identity,episode=int(ep),n_windows=int(mask.sum()),transition_ids=json.dumps(d['transition'][mask].tolist()),prediction_error_sum=float(err[mask].sum()),copy_error_sum=float(copy[mask].sum()),**sub))
  checks.append(dict(model=name,condition=color,Q_reproduced=True,endpoint_delta_parity_max=parity,copy_MSE=m['copy_MSE'],target_variance=m['target_variance']))
lookup={(r['model'],r['condition']):r for r in agg}
rounded={('D4','default'):(.179,.037),('D4','redBlock'):(2.491,2.926),('D6','default'):(.182,.027),('D6','redBlock'):(2.946,4.208),('C4','default'):(.174,.053),('C4','redBlock'):(.486,.256),('C6','default'):(.223,.031),('C6','redBlock'):(.501,.066)}
for a,b in [('D4','D5'),('D6','D7'),('C4','C5'),('C6','C7')]:
 for c in ('default','redBlock'):
  u,v=lookup[a,c],lookup[b,c];r=dict(direct=a,residual=b,condition=c,n_windows=270,n_trajectories=15,training_seeds=1)
  for val,published in zip((u['Q'],v['Q']),rounded[a,c]):assert abs(val-published)<=.000501
  for key in ('Q','prediction_MSE','copy_MSE','target_normalized_error'):
   ar,br=boots[a,c][key],boots[b,c][key]
   r.update({key+'_direct':u[key],key+'_residual':v[key],key+'_difference':v[key]-u[key],key+'_ratio':v[key]/u[key],key+'_diff_low':float(np.quantile(br-ar,.025)),key+'_diff_high':float(np.quantile(br-ar,.975)),key+'_ratio_low':float(np.quantile(br/ar,.025)),key+'_ratio_high':float(np.quantile(br/ar,.975))})
  # Exact multiplicative attribution; no order-dependent percentage allocation.
  r.update(log_Q_ratio=float(np.log(v['Q']/u['Q'])),log_numerator_ratio=float(np.log(v['prediction_MSE']/u['prediction_MSE'])),minus_log_denominator_ratio=float(-np.log(v['copy_MSE']/u['copy_MSE'])),success_direct=u['success_seed100_pct'],success_residual=v['success_seed100_pct'])
  assert np.isclose(r['log_Q_ratio'],r['log_numerator_ratio']+r['minus_log_denominator_ratio'])
  contrasts.append(r)
  da,db=data[a,c],data[b,c]
  for ep in np.unique(da[4]['episode']):
   mask=da[4]['episode']==ep;pa=da[2][mask].sum();pb=db[2][mask].sum();ca=da[3][mask].sum();cb=db[3][mask].sum();n=int(mask.sum())
   paired.append(dict(direct=a,residual=b,condition=c,episode=int(ep),transition_ids=json.dumps(da[4]['transition'][mask].tolist()),n_windows=n,dimensions=384,cohort=u['cohort'],protocol=u['protocol'],checkpoint_direct=u['checkpoint_sha256'],checkpoint_residual=v['checkpoint_sha256'],prediction_MSE_direct=pa/n/384,prediction_MSE_residual=pb/n/384,copy_MSE_direct=ca/n/384,copy_MSE_residual=cb/n/384,Q_direct=pa/ca,Q_residual=pb/cb))
write('aggregate.csv',agg);write('per_trajectory.csv',per);write('paired_per_trajectory.csv',paired);write('contrasts.csv',contrasts)
# Audited independent candidate bank, including C4 and D6 from p3 expansion.
srcpath=P.parent/'subspace_geometry_followup_2026-12-02/subspace_manifest.json';pin(srcpath);source=json.loads(srcpath.read_text());aroot=Path('/home/jinwoo/adajepa-visual-robustness/reports/mechanism_analysis_20261202_v1');action=[]
for name in names:
 for c in ('default','redBlock'):
  for h in (1,3):
   if name in ('D4','D5'):
    action.append(dict(model=name,condition=c,horizon=h,status='missing audited bank',starts=0,candidates=0,cosine=None,NSE=None));continue
   root=aroot/'p3_candidates' if name in ('C4','D6') else aroot;ys=[];ps=[]
   assert source['checkpoints'][name]['sha256']==lookup[name,c]['checkpoint_sha256']
   for start in range(15):
    p=root/'cache'/f'{name}_h{h}_start_{start:03d}_{c}.npz';assert pin(p)==source['hashes'][str(p)];f=np.load(p)
    y=f['y'][:,:384].astype(float);pr=f['p'][:,:384].astype(float);assert y.shape==(32,384);ys.append(y-y.mean(0));ps.append(pr-pr.mean(0))
   y=np.stack(ys);pr=np.stack(ps);den=np.linalg.norm(y,axis=2)*np.linalg.norm(pr,axis=2);valid=den>1e-20
   action.append(dict(model=name,condition=c,horizon=h,status='audited cache',starts=15,candidates=32,cosine=float(np.mean(np.sum(y*pr,axis=2)[valid]/den[valid])),NSE=float(np.sum((pr-y)**2)/np.sum(y*y))))
write('action_supplement.csv',action)
for file in ('models/visual_world_model.py','scripts/probe_transition_subspaces.py','scripts/robustness_suite/analyse.py'):pin(ROOT/file)
(P/'config_audit.json').write_text(json.dumps(configs,indent=2)+'\n')
(P/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
(P/'provenance.json').write_text(json.dumps(dict(files=pins,bootstrap=dict(seed=20261207,draws=2000,cluster='physical trajectory',paired=True),inference=False,training=False,checkpoint_load=False,precision='cached float32 latents; float64 reductions',endpoint_limitation='original standalone predicted endpoints not stored; endpoint reconstructed from cached source and predicted_delta, verified against native extraction semantics and delta-space arithmetic'),indent=2)+'\n')
print('All16 model-condition rows,8 contrasts,240 per-trajectory rows verified.')
for r in contrasts:print(r['direct'],r['condition'],'Q',r['Q_direct'],r['Q_residual'],'P ratio',r['prediction_MSE_ratio'],'copy ratio',r['copy_MSE_ratio'],'V-normalized',r['target_normalized_error_direct'],r['target_normalized_error_residual'])
