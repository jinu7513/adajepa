"""Execution-order override only: paired full-data fits -> OFF deployments first.
Original scientific protocol, sources, outputs and16h/40GiB budget are unchanged.
"""
import importlib.util,os,sys,time,signal,subprocess,fcntl
from pathlib import Path
BASE=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16')
DEST=BASE/'matched_fresh_predictor_20261206';CONTROL=BASE/'deployment_priority_20261207'
SPEC=importlib.util.spec_from_file_location('original_matched_fresh',DEST/'runner.py')
m=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(m)

def order():
 full=[(e,mode,s,8192) for s in (0,1,2) for e in ('S7','C7') for mode in ('direct','residual')]
 small=[(e,mode,s,n) for n in (1024,4096) for e in ('S7','C7') for mode in ('direct','residual') for s in (0,1,2)]
 return full+small

def pipeline():
 original_train=m.train;original_deploy=m.deploy
 def deploy_once(cell,color):
  out=DEST/'deployment'/m.name(cell)/color
  if (out/'complete.json').exists():
   d=m.imports();import pusht_deployment_seeds as check
   done=m.read(out/'complete.json');outcomes=check.terminal_outcomes(out)
   assert done['state']=='complete' and done['tasks']==50 and done['successes']==sum(outcomes.values()) and done['adaptation_steps']==0
   assert check.physical_targets(out/'plan_targets.pkl')==m.read(DEST/'protocol.json')['physical_target_hash']
   assert m.read(out/'weights_unchanged.json')['state']=='passed'
   assert m.digest(DEST/'packages'/m.name(cell)/'checkpoints/model_fresh10000.pth')==done['checkpoint_sha256']
   return
  original_deploy(cell,color)
 def train_then_deploy(cell):
  original_train(cell)
  if cell[3]!=8192:return
  block=[(e,mode,cell[2],8192) for e in ('S7','C7') for mode in ('direct','residual')]
  if not all((DEST/'fits'/m.name(c)/'complete.json').exists() for c in block):return
  manifests=[m.read(DEST/'fits'/m.name(c)/'complete.json') for c in block]
  assert all(r['state']=='complete' and r['steps']==10000 for r in manifests)
  assert len({r['initial_predictor_hash'] for r in manifests})==1
  assert len({r['schedule_digest'] for r in manifests})==1
  for c in block:
   for color in ('default','redBlock'):
    m.save(DEST/'progress.json',dict(stage='deployment',fit=m.name(c),color=color,order_override='paired full-data block before smaller budgets'))
    deploy_once(c,color)
 m.fits=order;m.train=train_then_deploy;m.deploy=deploy_once;m.pipeline()

def safe_disk_bytes(root):
 total=0
 for path in Path(root).rglob('*'):
  try:
   if path.is_file() and not path.is_symlink():total+=path.stat().st_size
  except FileNotFoundError:pass  # Concurrent atomic checkpoint/log rename.
 return total

def run():
 assert os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1'
 state=m.read(m.QUEUE/'jobs'/m.JOB/'status.json');assert state['state']=='running' and state['pid']==os.getppid() and str(state['gpu'])==os.environ.get('CUDA_VISIBLE_DEVICES')
 override=m.read(CONTROL/'matched_order_override.json');assert m.digest(__file__)==override['runner_sha256']
 p=m.validate()
 with (DEST/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (DEST/'execution.json').exists():raise RuntimeError('Previous execution preserved; inspect before retry')
  start=time.monotonic();m.save(DEST/'execution.json',dict(started=time.time(),gpu=state['gpu'],budget_seconds=p['gpu_seconds'],storage_bytes=p['storage_bytes'],order_override=override))
  child=subprocess.Popen([m.PYTHON,'-u',str(CONTROL/'matched_deployment_first.py'),'pipeline'],cwd=m.LIVE,start_new_session=True,env=dict(os.environ,MATCHED_SUPERVISOR_PID=str(os.getpid())))
  reason=None
  try:
   while child.poll() is None:
    elapsed=time.monotonic()-start;size=safe_disk_bytes(DEST);m.save(DEST/'budget_ledger.json',dict(elapsed_gpu_seconds=elapsed,storage_bytes=size,limit_gpu_seconds=p['gpu_seconds'],limit_storage_bytes=p['storage_bytes']))
    reason=m.budget_reason(elapsed,size,p['gpu_seconds'],p['storage_bytes'])
    if reason:break
    time.sleep(2)
  finally:
   if child.poll() is None:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  m.save(DEST/'execution_result.json',dict(exit_code=child.returncode,stop_reason=reason,elapsed_gpu_seconds=time.monotonic()-start))
  assert child.returncode==0 and reason is None,'Partial artifacts preserved'
  assert m.read(DEST/'pipeline_complete.json')['state']=='complete'
  m.save(DEST/'complete.json',dict(state='complete',fits=36,deployment_cells=24,elapsed_gpu_seconds=time.monotonic()-start))
if __name__=='__main__':globals()[sys.argv[1]]()
