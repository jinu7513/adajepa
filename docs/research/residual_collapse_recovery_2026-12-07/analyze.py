import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
import sys,json,hashlib,csv
from pathlib import Path
import numpy as np
ROOT=Path('/home/jinwoo/adajepa-two-track');sys.path.insert(0,str(ROOT))
from scripts.deploy_factorial16_all import result
BASE=ROOT/'two_track_outputs/seed0_a5500/factorial16'
CACHE=BASE/'robustness_suite_20261201/analysis'
OUT=Path(__file__).resolve().parent
pins={}
def pin(p):
 p=Path(p);h=hashlib.sha256(p.read_bytes()).hexdigest();pins[str(p)]=h;return h
def write(name,rows):
 with (OUT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def metrics(z,d,p):
 z=z.astype(float);d=d.astype(float);p=p.astype(float);c=z-z.mean(0)
 s=np.linalg.svd(c,compute_uv=False)**2;total=s.sum();v=float(np.mean(np.sum(c*c,1)));raw=float(np.mean(np.sum(z*z,1)))
 weights=s[s>0]/total if total>0 else np.array([])
 e=float(np.mean(np.sum(d*d,1)));err=float(np.mean(np.sum((p-d)**2,1)))
 return dict(state_rank=float(np.exp(-sum(weights*np.log(weights)))) if total>0 else 0.,
  state_variance=v,state_radius=v**.5,raw_state_rms=raw**.5,state_relative_variance=v/raw if raw else None,
  transition_energy=e,transition_rms=e**.5,transition_coordinate_rms=(e/z.shape[1])**.5,
  transition_over_state_variance=e/v if v else None,prediction_mse=err/z.shape[1],Q=err/e if e>1e-20 else None)
# Algebra checks: scale invariance, copy=1, perfect=0, constant rank=0.
rng=np.random.default_rng(12);z=rng.normal(size=(30,8));d=rng.normal(size=z.shape)
a=metrics(z,d,np.zeros_like(d));assert abs(a['Q']-1)<1e-12
assert metrics(z,d,d)['Q']==0 and metrics(np.ones_like(z),d,d)['state_rank']==0
b=metrics(z*3,d*3,np.zeros_like(d));assert np.isclose(a['state_rank'],b['state_rank']) and np.isclose(b['state_variance'],9*a['state_variance'])
rows=[];per=[];ident={};reference={};data={};deploy=[]
models=json.loads((BASE/'manifest.json').read_text());models={m['id']:m for m in models}
pin(CACHE/'protocol.json')
for name in [f'{g}{i}' for g in 'DC' for i in range(8)]:
 folder=CACHE/name;mark=json.loads((folder/'complete.json').read_text());assert not mark['smoke']
 cp=BASE/name/'checkpoints/model_5.pth';assert pin(cp)==mark['checkpoint_sha256'];pin(folder/'complete.json');pin(folder/'features.npz')
 f=np.load(folder/'features.npz');rep=json.loads((folder/'results.json').read_text());pin(folder/'results.json');assert rep['checkpoint_sha256']==mark['checkpoint_sha256']
 ident[name]=dict(checkpoint_sha256=mark['checkpoint_sha256'],epoch=5)
 for color in ('train','default','redBlock'):
  ids=np.c_[f[color+'_episode'],f[color+'_transition']]
  if color not in reference:reference[color]={k:f[color+'_'+k].copy() for k in ('episode','transition','physical_state','physical_delta','actions')}
  for k,ref in reference[color].items():assert np.array_equal(f[color+'_'+k],ref),(name,color,k)
  assert len(ids)==(864 if color=='train' else 270)
  z,d,p=[f[color+'_'+k] for k in ('z','observed_delta','predicted_delta')];m=metrics(z,d,p)
  assert np.allclose(f[color+'_next_z']-z,d,rtol=1e-5,atol=1e-7)
  success=None;rmse=None
  if color!='train':
   vals,path,gate=result(models[name],'cem',color);assert vals is not None and len(vals)==50,(name,color,path)
   success=100*sum(vals.values())/50
   for file in ('complete.json','logs.json','per_iter_logs.json'):pin(path/file)
   deploy.append(dict(model=name,color=color,successes=sum(vals.values()),n=50,success_pct=success,path=str(path),gate=gate))
   curves=rep['analysis']['colors'][color]['curves'];full=next(c for c in curves if c['k']==384)
   rmse=full['state_readout']['block_position_rmse_px']
  rows.append(dict(model=name,color=color,windows=len(ids),trajectories=len(np.unique(ids[:,0])),**m,success_pct=success,block_readout_rmse=rmse))
  if color!='train':
   ds=[];es=[]
   for ep in np.unique(ids[:,0]):
    mask=ids[:,0]==ep;obs=float(np.mean(np.sum(d[mask].astype(float)**2,1)));err=float(np.mean(np.sum((p[mask].astype(float)-d[mask])**2,1)))
    per.append(dict(model=name,color=color,episode=int(ep),observed_energy=obs,error_energy=err));ds.append(obs);es.append(err)
   data[name,color]=(np.array(ds),np.array(es))
 print(name,[(r['color'],round(r['state_rank'],2),r['state_variance'],r['Q']) for r in rows if r['model']==name],flush=True)
assert not set(reference['train']['episode']) & set(reference['default']['episode'])
for k in reference['default']:assert np.array_equal(reference['default'][k],reference['redBlock'][k])
write('state_temporal.csv',rows);write('per_episode.csv',per);write('deployment.csv',deploy)
boot=np.random.default_rng(20261207).integers(0,15,(2000,15));contrasts=[]
for group in 'DC':
 for a,b,label in [(1,5,'SIGReg_given_residual'),(1,3,'inverse_given_residual'),(5,7,'inverse_given_residual_SIGReg'),(0,1,'residual_alone'),(2,3,'residual_given_inverse'),(4,5,'residual_given_SIGReg'),(6,7,'residual_given_both')]:
  for color in ('default','redBlock'):
   da,ea=data[group+str(a),color];db,eb=data[group+str(b),color]
   for metric,estimate,samples in [('Q',eb.mean()/db.mean()-ea.mean()/da.mean(),eb[boot].mean(1)/db[boot].mean(1)-ea[boot].mean(1)/da[boot].mean(1)),('transition_energy',db.mean()-da.mean(),(db-da)[boot].mean(1))]:
    contrasts.append(dict(a=group+str(a),b=group+str(b),color=color,contrast=label,metric=metric,difference=estimate,ci_low=np.quantile(samples,.025),ci_high=np.quantile(samples,.975)))
write('paired_contrasts.csv',contrasts)
# Independent candidate cohort: supplement, never impute absent arms.
source_manifest=OUT.parent/'subspace_geometry_followup_2026-12-02/subspace_manifest.json'
pin(source_manifest);source=json.loads(source_manifest.read_text())
action=[];AR=Path('/home/jinwoo/adajepa-visual-robustness/reports/mechanism_analysis_20261202_v1')
for name in ('C5','C7','D7','C6'):
 assert source['checkpoints'][name]['sha256']==ident[name]['checkpoint_sha256']
 for h in (1,3):
  for color in ('default','redBlock'):
   actual=[];pred=[]
   for start in range(15):
    path=AR/'cache'/f'{name}_h{h}_start_{start:03d}_{color}.npz';assert pin(path)==source['hashes'][str(path)];f=np.load(path)
    y=f['y'][:,:384].astype(float);p=f['p'][:,:384].astype(float)
    assert y.shape==(32,384);actual.append(y-y.mean(0));pred.append(p-p.mean(0))
   y=np.stack(actual);p=np.stack(pred);norm=np.linalg.norm(y,axis=2)*np.linalg.norm(p,axis=2);valid=norm>1e-20
   action.append(dict(model=name,color=color,horizon=h,starts=15,candidates=32,response_NSE=np.sum((p-y)**2)/np.sum(y*y),response_cosine=np.mean(np.sum(p*y,axis=2)[valid]/norm[valid]),actual_response_energy=np.mean(np.sum(y*y,axis=2))))
write('action_supplement.csv',action)
(OUT/'manifest.json').write_text(json.dumps(dict(files=pins,checkpoints=ident,checks='four metric algebra checks; complete cache markers; matched physical windows; checkpoint hashes; deployment outcomes',missing_action_banks=['C1','C3','D1','D3','D5'],compute='cache-only CPU,2 threads'),indent=2)+'\n')
