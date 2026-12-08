"""Bounded C6/C7 legacy fresh-predictor deployment; no training or adaptation."""
import os,sys,json,time,hashlib,fcntl,subprocess,signal,importlib.util
from pathlib import Path
LIVE=Path('/home/jinwoo/adajepa-two-track');BASE=LIVE/'two_track_outputs/seed0_a5500/factorial16'
DEST=BASE/'legacy_fresh_deployment_20261207';MATCHED=BASE/'matched_fresh_predictor_20261206'
QUEUE=Path('/home/jinwoo/adajepa-visual-robustness/long_training_20261202')
JOB='legacy_c6_c7_fresh_deployment_20261207';PYTHON='/home/jinwoo/.venvs/adajepa/bin/python'
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def read(p):return json.loads(Path(p).read_text())
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def imports():
 sys.path.insert(0,str(LIVE));sys.path.insert(0,str(MATCHED/'helpers'))
 import pusht_deployment_seeds as d
 return d
def cells():return [(e,m,s,c) for s in (0,1,2) for e in ('C6','C7') for m in ('direct','residual') for c in ('default','redBlock')]
def fit_name(e,m,s):return f'{e}_{m}_seed{s}'
def arguments(package,color,out):
 args=imports().command(package,color,100,out)
 args=[{'model_epoch=5':'model_epoch=fresh10000','planner.adapt.steps=1':'planner.adapt.steps=0','planner.adapt.lr=0.0005':'planner.adapt.lr=0'}.get(v,v) for v in args]
 args[1:2]=[str(DEST/'runner.py'),'plan'];return args
def validate():
 p=read(DEST/'protocol.json')
 for f,h in p['pinned_files'].items():assert digest(f)==h,'Changed input: '+f
 return p

def prepare():
 import shutil,torch
 from omegaconf import OmegaConf
 imports();from fresh_predictor_compatibility import assemble
 from scripts.frozen_predictor_study import state_hash
 torch.set_num_threads(2);DEST.mkdir(exist_ok=True)
 if (DEST/'protocol.json').exists():raise RuntimeError('Existing preparation preserved')
 shutil.copy2(__file__,DEST/'runner.py')
 legacy=BASE/'frozen_predictor_2x2_20261202';old=read(legacy/'cache_manifest.json');audit=read('/home/jinwoo/adajepa-paper-b/docs/research/matched_fresh_predictor_design_2026-12-06/audit.json')
 ref=audit['shared_reference'];pins=dict(read(MATCHED/'protocol.json')['pinned_files']);pins[str(DEST/'runner.py')]=digest(DEST/'runner.py')
 packages=[]
 for e,m,s in [(e,m,s) for s in (0,1,2) for e in ('C6','C7') for m in ('direct','residual')]:
  name=fit_name(e,m,s);fit=legacy/'fits'/name;cp=fit/'predictor_step10000.pt';ec=BASE/e/'checkpoints/model_5.pth'
  prior=next(r for r in audit['fits'] if r['fit']==name);assert digest(cp)==prior['checkpoint_sha256']
  done=read(fit/'complete.json');assert done['state']=='complete' and done['steps']==10000
  wm,cfg,p,components=assemble(ec,ref['path'],cp,OmegaConf.load(BASE/e/'hydra.yaml'))
  assert p['step']==10000 and p['protocol']['mode']==m
  assert state_hash(wm.encoder)==old['encoder_checkpoints'][e]['encoder_state_hash']
  assert state_hash(wm.action_encoder)==ref['module_hashes']['action'] and state_hash(wm.proprio_encoder)==ref['module_hashes']['proprio']
  package=DEST/'packages'/name;(package/'checkpoints').mkdir(parents=True,exist_ok=True)
  OmegaConf.save(cfg,package/'hydra.yaml');target=package/'checkpoints/model_fresh10000.pth'
  torch.save(dict(**{k:v for k,v in components.items() if v is not None},epoch=5,encoder_epoch=5,predictor_step=10000,artifact_kind='legacy_cross_color_fresh'),target)
  for f in [cp,ec,fit/'complete.json',package/'hydra.yaml',target]:pins[str(f)]=digest(f)
  packages.append(dict(fit=name,checkpoint=str(target),sha256=digest(target),source_predictor=str(cp)))
  del wm,components,p
 protocol=dict(version='legacy-fresh-deployment-v1',authorization='December7 user: prioritize fresh predictor deployment after current epoch finishes',training_protocol='legacy cross-color; separate from matched same-color S7/C7 study',adaptation_steps=0,eval_seed=100,tasks_per_cell=50,cells=24,packages=packages,gpu_seconds=16*3600,storage_bytes=40*1024**3,physical_target_hash=read(MATCHED/'protocol.json')['physical_target_hash'],pinned_files=pins)
 save(DEST/'protocol.json',protocol)
 # Exercise actual Hydra entrypoint for all24 cells, CPU config resolution only.
 results=[]
 for e,m,s,c in cells():
  out=DEST/'deployment'/fit_name(e,m,s)/c
  args=arguments(DEST/'packages'/fit_name(e,m,s),c,out)+['--cfg','job','--resolve']
  result=subprocess.run(args,cwd=LIVE,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'),capture_output=True,text=True,timeout=30)
  if result.returncode:raise RuntimeError(result.stderr[-3000:])
  resolved=OmegaConf.create(result.stdout)
  assert resolved.model_epoch=='fresh10000' and resolved.planner.adapt.steps==0
  assert resolved.planner.sub_planner.num_samples==200
  results.append(dict(fit=fit_name(e,m,s),color=c,config_passed=True))
 save(DEST/'validation.json',dict(state='passed',packages=12,resolved_cells=results,prior_native_cpu_parity='12 legacy checkpoints audited December6; preserved source hashes'))
 print('Prepared12 packages;24 real configuration entrypoints passed',flush=True)

def plan():
 spec=importlib.util.spec_from_file_location('matched_original',MATCHED/'runner.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 module.plan_entry()
def safe_disk_bytes(root):
 total=0
 for path in Path(root).rglob('*'):
  try:
   if path.is_file() and not path.is_symlink():total+=path.stat().st_size
  except FileNotFoundError:pass  # Concurrent atomic checkpoint/log rename.
 return total

def run():
 assert os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1'
 st=read(QUEUE/'jobs'/JOB/'status.json');assert st['state']=='running' and st['pid']==os.getppid() and str(st['gpu'])==os.environ.get('CUDA_VISIBLE_DEVICES')
 p=validate();assert read(DEST/'validation.json')['state']=='passed';d=imports()
 with (DEST/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (DEST/'execution.json').exists():raise RuntimeError('Prior execution preserved; inspect before retry')
  start=time.monotonic();save(DEST/'execution.json',dict(started=time.time(),gpu=st['gpu'],seconds=p['gpu_seconds']))
  for e,m,s,c in cells():
   name=fit_name(e,m,s);out=DEST/'deployment'/name/c
   if out.exists() and list(out.iterdir()):raise RuntimeError('Prior cell output preserved')
   out.mkdir(parents=True,exist_ok=True);args=arguments(DEST/'packages'/name,c,out)
   save(DEST/'progress.json',dict(state='deployment',fit=name,color=c,elapsed_seconds=time.monotonic()-start));save(out/'command.json',args)
   with (out/'eval.log').open('w') as f:
    child=subprocess.Popen(args,cwd=LIVE,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    reason=None
    try:
     while child.poll() is None:
      elapsed=time.monotonic()-start;size=safe_disk_bytes(DEST)
      save(DEST/'budget_ledger.json',dict(elapsed_seconds=elapsed,storage_bytes=size))
      if elapsed>=p['gpu_seconds']-20 or size>=p['storage_bytes']-1024**3:reason='budget_limit';break
      time.sleep(2)
    finally:
     if child.poll() is None:
      os.killpg(child.pid,signal.SIGTERM)
      try:child.wait(timeout=10)
      except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
    assert child.returncode==0 and reason is None,'Incomplete cell preserved'
   outcomes=d.terminal_outcomes(out);assert d.physical_targets(out/'plan_targets.pkl')==p['physical_target_hash']
   assert read(out/'weights_unchanged.json')['state']=='passed'
   save(out/'complete.json',dict(state='complete',successes=sum(outcomes.values()),tasks=50,fit=name,color=c,adaptation_steps=0))
  validate();save(DEST/'complete.json',dict(state='complete',cells=24,tasks=1200,elapsed_seconds=time.monotonic()-start))

def register():
 validate();assert read(DEST/'validation.json')['state']=='passed'
 path=QUEUE/'legacy_fresh_deployment_jobs.json';assert not path.exists(),'Already registered'
 save(path,[dict(id=JOB,family='deployment_priority',priority=-2000,command=[PYTHON,'-u',str(DEST/'runner.py'),'run'],cwd=str(LIVE),completion=str(DEST/'complete.json'),completion_kind='json_complete',depends=[],env=dict(ADAJEPA_QUEUE_OWNS_GPU='1',DATASET_DIR='/home/jinwoo/adajepa-experiments/data_full'),authorization='December7: fresh deployment first, at completed epoch boundary;24 legacy C6/C7 OFF cells,16h/40GiB cap')])
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='plan':plan()
 else:globals()[mode]()
