"""Persistent non-preempting queue for explicitly authorized December2 long training."""
import argparse,fcntl,json,os,subprocess,time,signal,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
QUEUE=Path(os.environ.get('ADAJEPA_ANALYSIS_ROOT',ROOT.parent/'adajepa-visual-robustness'))/'long_training_20261202'
LOCKROOT=Path(os.environ.get('ADAJEPA_OUTPUT_ROOT',ROOT/'two_track_outputs/seed0_a5500/factorial16'))
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(x,indent=2));q.replace(p)
def read(p):return json.loads(Path(p).read_text()) if Path(p).exists() else {}
def status_path(job):return QUEUE/'jobs'/job['id']/'status.json'
def eligible(job):return all(read(QUEUE/'jobs'/dep/'status.json').get('state')=='complete' for dep in job.get('depends',[]))
def gpu_free(gpu):
 # Memory-only headroom permits collisions with small evaluators. Reject any compute PID.
 pids=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
 used=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
 return not pids and used<1000

def register_medium():
 from scripts.medium_training import command
 if not (ROOT/'preparation/READY.json').exists():raise RuntimeError('Missing READY')
 if read(QUEUE/'medium_readiness.json').get('state')!='passed':raise RuntimeError('Revalidate actual dataset before registering')
 jobs=[]
 for i,name in enumerate(['D0','D7','S7','C7','S0','C0']):
  jobs.append(dict(id='medium_'+name,family='medium',priority=i,command=command(name,20),cwd=str(ROOT),completion=str(ROOT/f'outputs/epochs20/{name}/checkpoints/model_20.pth'),completion_kind='checkpoint_epoch',expected_epoch=20,env={},depends=[]))
 save(QUEUE/'medium_jobs.json',jobs)
 save(QUEUE/'authorization.json',dict(user_request='Use idle GPUs for PointMaze medium D/S/C0,7 and/or encoder-predictor separation; maximize utilization',date='2026-12-02',medium_epochs=20,medium_seed=0,models=[x['id'] for x in jobs],basis='20 epochs was the previously discussed Medium budget, now explicitly launched under the user training request',preemption=False))

def completed(job):
 p=Path(job['completion'])
 if not p.exists():return False
 if job['completion_kind']=='checkpoint_epoch':
  import torch
  a=torch.load(p,map_location='cpu',weights_only=False)
  return int(a.get('epoch',-1))==job['expected_epoch'] and int(a.get('optimizer_steps',0))>0
 return read(p).get('state')=='complete'

def worker(gpu,prefer):
 QUEUE.mkdir(exist_ok=True);wp=QUEUE/f'gpu{gpu}_status.json'
 with (QUEUE/f'.worker{gpu}.lock').open('a') as own:
  fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   jobs=[]
   for p in QUEUE.glob('*_jobs.json'):jobs+=read(p)
   candidates=sorted(jobs,key=lambda j:(j['family']!=prefer,j['priority'],j['id']))
   remaining=[j for j in candidates if read(status_path(j)).get('state') not in ['complete','failed']]
   if not remaining:save(wp,dict(state='complete',updated=time.time(),gpu=gpu));return
   # Admission lease: shared evaluators and exclusive training cannot race.
   with (LOCKROOT/f'.shared-eval-gpu{gpu}.lock').open('a') as admission:
    try:fcntl.flock(admission,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:save(wp,dict(state='waiting_for_shared_evaluation_lease',gpu=gpu,updated=time.time()));time.sleep(15);continue
    with (LOCKROOT/f'.worker-gpu{gpu}.lock').open('a') as gl:
     try:fcntl.flock(gl,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:save(wp,dict(state='waiting_for_gpu_lock',gpu=gpu,updated=time.time()));time.sleep(15);continue
     if not gpu_free(gpu):save(wp,dict(state='waiting_for_active_compute',gpu=gpu,updated=time.time()));time.sleep(15);continue
     selected=None;lock=None
     for job in remaining:
      if not eligible(job):continue
      d=QUEUE/'jobs'/job['id'];d.mkdir(parents=True,exist_ok=True);jl=(d/'.job.lock').open('a')
      try:fcntl.flock(jl,fcntl.LOCK_EX|fcntl.LOCK_NB)
      except BlockingIOError:jl.close();continue
      if read(status_path(job)).get('state') in ['complete','failed']:jl.close();continue
      if completed(job):save(status_path(job),dict(state='complete',reused=True,updated=time.time()));jl.close();continue
      selected=job;lock=jl;break
     if selected is None:save(wp,dict(state='waiting_for_dependencies_or_other_workers',gpu=gpu,updated=time.time()));time.sleep(15);continue
     job=selected;d=QUEUE/'jobs'/job['id'];started=time.time()
     env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',SDL_VIDEODRIVER='dummy',WANDB_MODE='offline',**job.get('env',{}))
     state=dict(state='running',gpu=gpu,job=job['id'],started=started,pid=os.getpid(),command=job['command'])
     save(status_path(job),state);save(wp,state)
     if job['family']=='medium':save(ROOT/'preparation/training_status.json',dict(training_started=True,queue=str(QUEUE),epoch_budget=20,updated=started))
     with (d/'run.log').open('a') as out:
      child=subprocess.Popen(job['command'],cwd=job['cwd'],env=env,stdout=out,stderr=subprocess.STDOUT)
      state['child_pid']=child.pid
      while child.poll() is None:
       state['updated']=time.time();save(status_path(job),state);save(wp,state);time.sleep(15)
     rc=child.returncode
     try:ok=rc==0 and completed(job)
     except Exception as e:ok=False;state['validation_error']=repr(e)
     state.update(state='complete' if ok else 'failed',exit_code=rc,finished=time.time(),elapsed_seconds=time.time()-started);save(status_path(job),state);save(wp,state);lock.close()
   # Release GPU reservation between jobs. Other registered evaluation workers can proceed.
   time.sleep(2)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--register-medium',action='store_true');p.add_argument('--gpu',type=int,choices=[0,1,2]);p.add_argument('--prefer',choices=['medium','separation'],default='medium');a=p.parse_args()
 if a.register_medium:register_medium()
 else:
  if a.gpu is None:p.error('--gpu required')
  worker(a.gpu,a.prefer)
