"""Bounded, user-authorized companion evaluations; no training preemption.
Only S7 OFF default/red, on GPU0 beside the identified existing S7 pipeline.
An admission lease prevents the updated GPU0 training queue from racing startup.
"""
import argparse,collections,fcntl,json,os,signal,subprocess,time
from pathlib import Path
from scripts.factorial16 import OUT,sha256
from scripts.adaptation_gain import save
from scripts.eval_baseline_shape_noise import command,identity
from scripts.report_factorial16 import outcomes

def read(p):return json.loads(Path(p).read_text()) if Path(p).exists() else {}
def ancestors(pid):
 seen=set()
 while pid>1 and pid not in seen:
  seen.add(pid)
  try:pid=int(Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[1])
  except (OSError,ValueError):break
 return seen

def gpu_sample(gpu):
 a=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],text=True).strip().split(',');return dict(time=time.time(),util=float(a[0]),memory_mib=float(a[1]),total_mib=float(a[2]))

def over_budget(samples,concurrent=True):
 return samples[-1]['memory_mib']>20000 or (concurrent and len(samples)>=12 and sum(x['util'] for x in list(samples)[-12:])/12>90)

def terminate_group(child):
 if child.poll() is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--dest',type=Path,required=True);ap.add_argument('--companion-parent',type=int,required=True);ap.add_argument('--exclusive',action='store_true');a=ap.parse_args();gpu=0;d=a.dest/'s7_off';d.mkdir(parents=True,exist_ok=True)
 with (OUT/'.shared-eval-gpu0.lock').open('a') as lease,(d/'.worker.lock').open('a') as own,(OUT/'.worker-gpu0.lock').open('a') as primary:
  fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if a.exclusive:fcntl.flock(primary,fcntl.LOCK_EX)
  row=next(x for x in read(OUT/'same_window_controls/manifest.json') if x['id']=='S7');cp=Path(row['output'])/'checkpoints/model_5.pth';assert cp.exists()
  policy=dict(exclusive=a.exclusive,gpu=gpu,max_parallel_evaluations=2,companion_parent=a.companion_parent,memory_limit_mib=20000,sustained_util_limit_percent=90,sustained_window_seconds=60,scope='Only two previously requested S7 CEM OFF cells; same identities and budgets',upstream_change='Epoch5 checkpoint/selection verified directly; no need to wait for independent GD/probe completion',admission_lease=str(OUT/'.shared-eval-gpu0.lock'),code_sha256=sha256(__file__))
  save(d/'shared_execution_policy.json',policy)
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
  for color in ['default','redBlock']:
   path=d/color;expected=dict(identity(row,'clean'),protocol='s7-off-followup-v1',adaptive=False,adapt_steps=0,adapt_lr=0.,color=color,gate_exception='Fixed epoch5, preserve original gate')
   if outcomes(path,expected=expected) is not None:continue
   assert sha256(cp)==expected['checkpoint_sha256']
   if (path/'per_iter_logs.json').exists():raise RuntimeError('Interrupted OFF output needs inspection; no overwrite')
   while True:
    pids=[int(p) for p in subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()];sample=gpu_sample(gpu)
    if len(pids)<=1 and all(a.companion_parent in ancestors(p) for p in pids) and sample['memory_mib']<2000 and sample['util']<40:break
    save(d/'status.json',dict(state='waiting_for_measured_headroom',gpu=0,color=color,compute_pids=pids,sample=sample));time.sleep(10)
   cmd=[x for x in command(row,'clean',path) if not x.startswith(('planner.adapt.steps=','planner.adapt.lr=','env_kwargs_override='))];cmd+=['planner.adapt.steps=0','planner.adapt.lr=0','planner.max_iter=20','env_kwargs_override='+('{color: Red}' if color=='redBlock' else 'null')]
   path.mkdir(parents=True,exist_ok=True);save(path/'command.json',cmd);start=time.time();samples=collections.deque(maxlen=12)
   with (path/'eval.log').open('a') as log,(path/'shared_gpu_samples.jsonl').open('a') as resource:
    child=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);state=dict(state='running',color=color,gpu=0,child_pid=child.pid,shared=True,started=start)
    try:
     while child.poll() is None:
      sample=gpu_sample(gpu);samples.append(sample);resource.write(json.dumps(sample)+'\n');resource.flush();save(d/'status.json',dict(state,updated_unix=time.time(),resource=sample))
      active=[int(p) for p in subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()]
      if over_budget(samples,concurrent=any(p!=child.pid for p in active)):terminate_group(child);save(d/'status.json',dict(state='stopped_resource_limit',color=color,gpu=0,resource=sample,reason='Only companion evaluator stopped; incomplete output is not a success/failure rate'));return
      time.sleep(5)
    finally:
     terminate_group(child)
   if child.returncode or outcomes(path,require_marker=False) is None:save(d/'status.json',dict(state='failed',color=color,exit_code=child.returncode));return
   assert sha256(cp)==expected['checkpoint_sha256']
   save(path/'complete.json',expected);save(path/'shared_execution.json',dict(started=start,finished=time.time(),gpu=0,checkpoint_unchanged=sha256(cp)==expected['checkpoint_sha256']))
  save(d/'status.json',dict(state='complete',updated_unix=time.time(),gpu=0,shared=True))
if __name__=='__main__':main()
