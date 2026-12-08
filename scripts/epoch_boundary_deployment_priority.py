"""Yield one GPU at an atomic completed-epoch checkpoint and resume that fit.

Explicit December7 user request. Never pauses a partial epoch checkpoint. All
changes are in queue metadata and new audit artifacts; training source is untouched.
"""
import os,sys,json,time,signal,fcntl,hashlib,subprocess,importlib.util
from pathlib import Path
LIVE=Path('/home/jinwoo/adajepa-two-track');BASE=LIVE/'two_track_outputs/seed0_a5500/factorial16'
sys.path.insert(0,str(LIVE))  # Resolve serialized model classes in the standalone monitor.
JOINT=BASE/'joint_training_seeds_20261205';DEST=BASE/'deployment_priority_20261207'
QUEUE=Path('/home/jinwoo/adajepa-visual-robustness/long_training_20261202')
PYTHON='/home/jinwoo/.venvs/adajepa/bin/python';PRIORITY_JOB='legacy_c6_c7_fresh_deployment_20261207'
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def process_identity(pid):
 p=Path('/proc')/str(pid)
 return dict(start_ticks=(p/'stat').read_text().rsplit(')',1)[1].split()[19],command=(p/'cmdline').read_bytes().split(b'\0'))
def matching_process(pid,ticks,output):
 try:
  p=process_identity(pid)
  return p['start_ticks']==ticks and b'train.py' in p['command'] and ('hydra.run.dir='+output).encode() in p['command']
 except (FileNotFoundError,ProcessLookupError):return False
def atomic_boundary(output,epoch):
 p=Path(output)/'checkpoints';a=p/f'model_{epoch}.pth';b=p/'model_latest.pth'
 try:return a.stat().st_ino==b.stat().st_ino and a.stat().st_dev==b.stat().st_dev
 except FileNotFoundError:return False

def validate_payload(payload,epoch):
 if payload.get('epoch')!=epoch or payload.get('partial_batch') not in (None,0):raise ValueError('Not a completed target epoch')
 for key in ('encoder','predictor','action_encoder','proprio_encoder','encoder_optimizer','predictor_optimizer','action_encoder_optimizer','rng_state'):
  if payload.get(key) is None:raise ValueError('Missing resumable state: '+key)
 if payload.get('optimizer_steps',0)<=0:raise ValueError('No optimizer progress')

def prepare():
 import shutil
 DEST.mkdir(exist_ok=True)
 if (DEST/'request.json').exists():raise RuntimeError('Existing request preserved')
 rows=read(JOINT/'protocol.json')['rows'];candidates=[]
 for gpu in range(3):
  state=read(QUEUE/f'gpu{gpu}_status.json')
  if state.get('state')!='running' or not state.get('job','').startswith('pusht_joint_seed2_'):continue
  name=state['job'].rsplit('_',1)[1];row=next(r for r in rows if r['id']==name and r['seed']==2);out=row['output']
  children=Path(f"/proc/{state['child_pid']}/task/{state['child_pid']}/children").read_text().split()
  train=[]
  for child in children:
   pid=int(child);ident=process_identity(pid)
   if b'train.py' in ident['command'] and ('hydra.run.dir='+out).encode() in ident['command']:train.append((pid,ident['start_ticks']))
  assert len(train)==1,(state['job'],train)
  completed=[int(p.stem.split('_')[1]) for p in (Path(out)/'checkpoints').glob('model_[0-9]*.pth')]
  target=max(completed,default=0)+1
  if target>=5:continue  # Final-epoch training finishes naturally; no interruption needed.
  candidates.append(dict(job=state['job'],gpu=gpu,output=out,target_epoch=target,trainer_pid=train[0][0],start_ticks=train[0][1],queue_worker_pid=state['pid']))
 assert candidates,'No eligible nonfinal training epoch to yield'
 shutil.copy2(__file__,DEST/'runner.py')
 save(DEST/'original_joint_jobs.json',read(QUEUE/'pusht_joint_training_seeds_jobs.json'))
 save(DEST/'request.json',dict(authorization='User requested deployment priority after current epoch finishes, December7',created=time.time(),candidates=candidates,maximum_yields=1,priority_job=PRIORITY_JOB,runner_sha256=digest(DEST/'runner.py'),joint_protocol_sha256=digest(JOINT/'protocol.json')))
 print('Prepared next-epoch boundary request for',len(candidates),'candidates; no process signalled')

def recover(pid,ticks,output,parent,parent_ticks):
 # Crash protection: if this coordinator disappears while its verified trainer
 # is stopped, let that exact process continue. Never target a reused PID.
 while matching_process(pid,ticks,output):
  try:alive=process_identity(parent)['start_ticks']==parent_ticks
  except (FileNotFoundError,ProcessLookupError):alive=False
  if not alive:
   os.kill(pid,signal.SIGCONT)
   save(DEST/'crash_recovery.json',dict(trainer_pid=pid,action='SIGCONT after coordinator exit',time=time.time()))
   return
  time.sleep(.5)

def watch():
 import torch
 torch.set_num_threads(2)
 with (DEST/'.watch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  req=read(DEST/'request.json');assert digest(__file__)==req['runner_sha256']
  assert read(DEST/'validation.json')['state']=='passed'
  assert read(BASE/'legacy_fresh_deployment_20261207/validation.json')['state']=='passed'
  jobs=read(QUEUE/'legacy_fresh_deployment_jobs.json');assert jobs[0]['id']==req['priority_job']
  while True:
   priority=QUEUE/'jobs'/req['priority_job']/'status.json'
   if priority.exists() and read(priority).get('state') in ('running','complete','failed'):
    save(DEST/'status.json',dict(state='no_yield_needed',reason='Priority job already admitted or terminated; do not interrupt extra training'));return
   live=False
   for c in req['candidates']:
    state=read(QUEUE/f"gpu{c['gpu']}_status.json")
    if state.get('job')!=c['job'] or state.get('state')!='running':continue
    if not matching_process(c['trainer_pid'],c['start_ticks'],c['output']):continue
    live=True
    if not atomic_boundary(c['output'],c['target_epoch']):continue
    # Stop launches immediately after the atomic final-epoch save, before validation.
    pid=c['trainer_pid'];stopped=False;committed=False
    try:
     subprocess.Popen([PYTHON,str(DEST/'runner.py'),'recover',str(pid),c['start_ticks'],c['output'],str(os.getpid()),process_identity(os.getpid())['start_ticks']],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
     os.kill(pid,signal.SIGSTOP);stopped=True
     if not matching_process(pid,c['start_ticks'],c['output']):raise RuntimeError('Process identity changed')
     if not atomic_boundary(c['output'],c['target_epoch']):raise RuntimeError('Checkpoint advanced before pause; resume without interruption')
     source=Path(c['output'])/'checkpoints'/f"model_{c['target_epoch']}.pth"
     payload=torch.load(source,map_location='cpu',weights_only=False);validate_payload(payload,c['target_epoch']);del payload
     retained=DEST/f"{c['job']}_epoch{c['target_epoch']}.pth"
     if not retained.exists():os.link(source,retained)
     sha=digest(retained)
     event=dict(**c,state='boundary_validated',checkpoint=str(retained),checkpoint_sha256=sha,paused_at=time.time(),resume='same output, optimizer and RNG state, total5 epochs',unsaved_work='Any sub-batch work after completed checkpoint is discarded; no saved epoch progress lost')
     save(DEST/'pause_event.json',event)
     # Publish resume command before terminating; the existing worker retains its lease.
     q=QUEUE/'pusht_joint_training_seeds_jobs.json';manifest=read(q)
     row=next(r for r in manifest if r['id']==c['job'])
     row['command']=[PYTHON,'-u',str(DEST/'runner.py'),'resume',c['job']]
     row['priority']=300;row['authorization']+=' December7: user-requested completed-epoch yield and resume.'
     save(q,manifest)
     # Only the verified training PID receives signals. Original wrapper exits and
     # the existing queue releases its own GPU lock; this watcher never bypasses it.
     os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT);stopped=False;committed=True
     status=QUEUE/'jobs'/c['job']/'status.json';deadline=time.monotonic()+120
     while time.monotonic()<deadline:
      current=read(status)
      if current.get('state')=='failed':break
      time.sleep(.5)
     else:raise RuntimeError('Queue did not acknowledge intentional release; artifacts retained')
     save(DEST/'released_attempt_status.json',current)
     event['state']='released_for_deployment';event['released_at']=time.time();save(DEST/'pause_event.json',event)
     save(status,dict(state='pending',reason='user_requested_completed_epoch_yield',resume_epoch=c['target_epoch'],checkpoint_sha256=sha,updated=time.time()))
     save(DEST/'status.json',dict(state='yielded_one_gpu',job=c['job'],gpu=c['gpu'],epoch=c['target_epoch'],resume_registered=True));return
    except BaseException as e:
     save(DEST/'error.json',dict(error=repr(e),committed=committed,time=time.time()))
     raise
    finally:
     if stopped and matching_process(pid,c['start_ticks'],c['output']):os.kill(pid,signal.SIGCONT)
   if not live:
    save(DEST/'status.json',dict(state='no_yield_needed',reason='All eligible trainers finished; queue priority applies naturally'));return
   save(DEST/'status.json',dict(state='waiting_for_completed_epoch_checkpoint',updated=time.time(),candidates=req['candidates']))
   time.sleep(.2)

def joint_module():
 spec=importlib.util.spec_from_file_location('original_joint_runner',JOINT/'runner.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def resume(cid):
 m=joint_module();p=m.read(JOINT/'protocol.json');m.validate_inputs(p)
 request=read(DEST/'request.json');assert digest(__file__)==request['runner_sha256'] and digest(JOINT/'protocol.json')==request['joint_protocol_sha256']
 ev=read(DEST/'pause_event.json');assert ev['job']==cid and ev['state']=='released_for_deployment'
 state=read(QUEUE/'jobs'/cid/'status.json');assert os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1' and state['pid']==os.getppid() and str(state['gpu'])==os.environ.get('CUDA_VISIBLE_DEVICES')
 row=next(r for r in p['rows'] if f"pusht_joint_seed{r['seed']}_{r['id']}"==cid);out=Path(row['output'])
 with (out/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert digest(out/'checkpoints/model_latest.pth')==ev['checkpoint_sha256'],'Checkpoint changed; inspect before resume'
  m.validate_checkpoint(out/'checkpoints/model_latest.pth',ev['target_epoch'])
  save(DEST/'resume_execution.json',dict(state='running',job=cid,from_epoch=ev['target_epoch'],gpu=state['gpu'],started=time.time()))
  with (out/'resume_after_deployment_priority.log').open('a') as log:subprocess.run(m.command(row),cwd=LIVE,env=os.environ.copy(),check=True,stdout=log,stderr=subprocess.STDOUT)
  checkpoints={str(e):m.validate_checkpoint(out/f'checkpoints/model_{e}.pth',e) for e in (3,5)}
  save(out/'training_complete.json',dict(state='complete',model=row['id'],seed=2,checkpoints=checkpoints,user_requested_pause=ev))
  with (out/'selection.log').open('a') as log:subprocess.run([PYTHON,'-m','scripts.select_factorial16',str(out)],cwd=LIVE,env=os.environ.copy(),check=True,stdout=log,stderr=subprocess.STDOUT)
  selection=read(out/'selection.json');m.validate_inputs(p);assert selection['checkpoint_metrics']['5']['sha256']==checkpoints['5']['sha256']
  save(out/'complete.json',dict(state='complete',protocol_sha256=digest(JOINT/'protocol.json'),model=row['id'],training_seed=2,epochs=5,checkpoints=checkpoints,original_gate_selected_epoch=selection['selected_epoch'],deployment='not run',user_requested_epoch_pause=True))
  save(DEST/'resume_execution.json',dict(state='complete',job=cid,epoch=5,finished=time.time()))
if __name__=='__main__':
 if sys.argv[1]=='recover':recover(int(sys.argv[2]),sys.argv[3],sys.argv[4],int(sys.argv[5]),sys.argv[6])
 elif sys.argv[1]=='resume':resume(sys.argv[2])
 else:globals()[sys.argv[1]]()
