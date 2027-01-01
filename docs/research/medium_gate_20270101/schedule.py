from gate import *
import fcntl,shutil,contextlib,traceback
from contextlib import ExitStack
B=H/'adajepa-two-track/two_track_outputs/seed0_a5500/factorial16'
registration=E/'manifest.json'
cohort=['D0','D7','S7','C7']
def uid(m,i):return f'medium_release_v2_{m}_seed{i}'
def inventory():
 original=get(G/'medium_release_recipe_v2_jobs.json')
 assert original==get(V/'registered_jobs.json')
 fits=[]
 for m in cohort:
  b,=[j for j in original if j['id']==uid(m,0)]
  assert b['cwd']==str(A) and Path(b['completion'])==output/m/'complete.json'
  fits.append(dict(id=b['id'],model=m,seed=0,kind='fit',argv=b['command'],completion=b['completion']))
 checks=[dict(id=f'{n}_{m}_{s}',kind='eval',model=n,seed=s,mode=m,argv=['bash',str(A/'maze_python.sh'),str(E/'evaluate.py'),n,m,str(s)]) for n in ('release','D0') for m in targets for s in seeds]
 return fits[:1]+checks+fits[1:]
def pins():
 files=[E/k for k in ['common01.py','gate.py','evaluate.py','schedule.py','PLAN.md','tasks.json']]
 files+=[Q/'native_pack_1/.hydra/config.yaml',Q/'tasks.json',Q/'strict_render.csv',Q/'released_trial.json',F/'runner.py',F/'pinned_files.json',F/'validation.json',A/'maze_python.sh',G/'medium_release_recipe_v2_jobs.json',V/'registered_jobs.json']
 files+=[p for p in Z.rglob('*') if p.suffix in ('.yaml','.py')]
 return {str(p):sha(p) for p in files}
def freeze():
 assert not registration.exists()
 assert get(F/'validation.json')['state']=='passed'
 assert get(F/'pinned_files.json')==get(V/'pinned_files.json')
 for p,h in get(F/'pinned_files.json').items():assert sha(Path(p))==h,p
 for p,r in get(F/'release_provenance.json')['files'].items():assert sha(F/p)==r['sha256']
 for p,h in get(Q/'freeze.json')['files'].items():assert sha(Path(p))==h,p
 assert len(get(E/'tasks.json'))==150
 jobs=inventory();assert len(set(j['id'] for j in jobs))==len(jobs)==16
 for j in jobs:
  if j['kind']=='fit':
   assert not Path(j['completion']).parent.exists() and not (G/'jobs'/j['id']/'status.json').exists()
  else:assert not (K/j['id']).exists()
 for m in cohort:
  assert sha(F/f'configs/{m}.yaml')==sha(V/f'configs/{m}.yaml')
  cfg=yaml.safe_load((F/f'configs/{m}.yaml').read_text());c=cfg['training']
  assert (c['seed'],c['epochs'],c['batch_size'],c['encoder_lr'],c['straighten'],cfg['frameskip'],cfg['encoder']['dim'])==(0,20,32,.0005,'cos1e-1',5,384)
 for n in ('D0','release'):
  for m in targets:
   d=K/f'smoke_{n}_{m}'
   assert len(get(d/'outcomes.json'))==1 and get(d/'protocol.json')['smoke']
 save(registration,dict(time=stamp(),jobs=jobs,thresholds=targets,seeds=seeds,pins=pins()))
def jobdir(j):return G/'jobs'/j['id'] if j['kind']=='fit' else K/j['id']
def state(j):
 f=jobdir(j)/'status.json'
 return get(f)['state'] if f.exists() else 'pending'
def verify_fit(j):
 f=Path(j['completion']);d=f.parent;r=get(f);ck=d/'checkpoints/model_20.pth'
 assert r['state']=='complete' and r['epoch']==20 and r['sha256']==sha(ck)
 audit=get(d/'data_sampling_audit.json')
 assert audit['episode_count']==3600 and audit['batch_size']==32 and audit['optimizer_steps_per_complete_epoch']==9113
 assert audit['window_count']==291600 and r['optimizer_steps']==182260,r
 assert all((d/f'checkpoints/model_{e}.pth').exists() for e in [5,10,15,20])
 cfg=yaml.safe_load((d/'hydra.yaml').read_text())
 assert cfg['training']['seed']==j['seed'] and cfg['env']['dataset']['color_seed']==j['seed']
 assert cfg['training']['epochs']==20 and cfg['training']['initial_checkpoint'] is None
 a=get(d/'appearance_pairs_epoch_1.json')
 assert a['mode']==cfg['training']['color_pair_mode'] and 'red' not in str(a['pair_counts']).lower()
 return r['sha256']
def ready(j,done,decision):
 if j['kind']=='eval':return j['model']=='release' or uid('D0',0) in done
 if j['model']=='D0':return j['seed']==0
 if decision!='pass' or uid('D0',0) not in done:return False
 return j['seed']==0 and j['model'] in cohort[1:]
def test_gate():
 selftest();jobs=inventory()
 assert len(jobs)==16 and {x['seed'] for x in jobs if x['kind']=='fit'}=={0}
 for state0 in ('pending','hold'):
  assert [j['model'] for j in jobs if j['kind']=='fit' and ready(j,{uid(m,0) for m in cohort},state0)]==['D0']
 assert len([j for j in jobs if ready(j,{uid('D0',0)},'pass') and j['kind']=='fit'])==4
 assert len([j for j in jobs if ready(j,{uid(m,0) for m in cohort},'pass')])==16
def take(stack,path):
 f=stack.enter_context(path.open('a'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f.fileno()
def gpu(g,stack):
 assert g in (1,2)
 if subprocess.run(['tmux','has-session','-t',f'=boundary01_{g}'],capture_output=True).returncode==0:return None
 # Protect the committed queue even across a detached worker restart.
 reg=get(R/'boundary_20270101/registration.json')
 for m,i,s in reg['cells']:
  f=W/'boundary01'/f'{m}_{i}_{s}'
  if not (f/'done.json').exists():
   if not (f/'job.json').exists() or get(f/'job.json')['gpu']==g or (f/'failed.json').exists():return None
 if get(W/f'joint_queue_20261214/gpu{g}_status.json')['state']!='complete':return None
 try:fds=[take(stack,p) for p in [G/f'.worker{g}.lock',B/f'.shared-eval-gpu{g}.lock',B/f'.worker-gpu{g}.lock']]
 except BlockingIOError:return None
 def smi(field):return subprocess.check_output(['nvidia-smi','-i',str(g),field,'--format=csv,noheader,nounits'],text=True).strip()
 if smi('--query-compute-apps=pid'):return None
 u,free=smi('--query-gpu=uuid,memory.free').split(',')
 if int(free)<22000:return None
 return u,fds
def execute(j,g,u,fds):
 assert pins()==get(registration)['pins']
 d=jobdir(j);assert state(j)=='claimed'
 if j['kind']=='fit':assert not Path(j['completion']).parent.exists()
 else:assert sha(checkpoint(j['model']))==(get(Q/'released_trial.json')['model'] if j['model']=='release' else get(output/'D0/complete.json')['sha256'])
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,PYTHONDONTWRITEBYTECODE='1',ADAJEPA_QUEUE_OWNS_GPU='1',PYTHONUNBUFFERED='1',LP_NUM_THREADS='1',SDL_VIDEODRIVER='dummy',MPLCONFIGDIR=str(K/f'mpl{g}'))
 env.pop('SMOKE01',None)
 env['PYTHONPATH']=str(Z if j['kind']=='eval' else U)
 status=dict(job=j['id'],gpu=g,device=u,started=stamp(),command=j['argv'])
 def update(s,**kw):save(d/'status.json',dict(**status,state=s,updated=time.time(),**kw))
 try:
  update('starting');print(stamp(),'start',j['id'],g,flush=True)
  with (d/'run.log').open('x') as log:
   p=subprocess.Popen(j['argv'],cwd=A,env=env,pass_fds=tuple(fds),stdout=log,stderr=log)
   status['pid']=p.pid;update('running')
   assert p.wait()==0,p.returncode
  if j['kind']=='fit':digest=verify_fit(j)
  else:
   out=check_eval(j['model'],j['mode'],j['seed'])
   digest=sha(d/'outcomes.json');save(d/'verified.json',dict(digest=digest,count=sum(r['success'] for r in out)))
  update('complete',digest=digest);print(stamp(),'complete',j['id'],flush=True)
 except BaseException:
  update('failed',error=traceback.format_exc());raise
def worker(g):
 test_gate()
 a=get(registration);assert a['pins']==pins() and a['jobs']==inventory()
 with ExitStack() as life:
  take(life,K/f'worker_{g}.lock')
  previous=None
  while True:
   request=None
   with ExitStack() as claim:
    with (K/'dispatch.lock').open('a') as serial:
     fcntl.flock(serial,fcntl.LOCK_EX)
     jobs=a['jobs'];done={j['id'] for j in jobs if state(j)=='complete'}
     decision=evidence()[0];message='waiting for prerequisites'
     if any(state(j)=='failed' for j in jobs):message='failed, review logs'
     elif decision=='hold':message='threshold missed, hold'
     elif len(done)==len(jobs):message='complete'
     else:
      j=next((x for x in jobs if state(x)=='pending' and ready(x,done,decision)),None)
      if j:
       message='waiting for PushT or GPU availability'
       lease=gpu(g,claim)
       if lease:
        u,fds=lease
        if shutil.disk_usage(K).free<20*1024**3:message='storage hold'
        else:
         try:
          if j['kind']=='fit':
           jobdir(j).mkdir(exist_ok=True)
           fds.append(take(claim,jobdir(j)/'.job.lock'))
           assert not Path(j['completion']).parent.exists()
          if j['kind']=='fit' and j['model']!='D0':
           assert evidence()[0]=='pass'
           for x in jobs:
            if x['kind']=='fit' and x['id'] in done and not x['seed']:verify_fit(x)
          # Claim atomically under the shared dispatch lock.
          jobdir(j).mkdir(exist_ok=j['kind']=='fit')
          save(jobdir(j)/'status.json',dict(state='claimed',job=j['id'],gpu=g,updated=time.time()))
          request=(j,g,u,fds);message='claimed '+j['id']
         except BlockingIOError:message='job locked'
     if message!=previous:
      print(stamp(),message,flush=True);previous=message
      save(K/f'worker_{g}.json',dict(status=message,time=stamp(),pid=os.getpid()))
    if request:execute(*request);continue
   if message in ['complete','threshold missed, hold','failed, review logs']:return
   time.sleep(90)
if __name__=='__main__':
 test_gate()
 if sys.argv[1]=='freeze':freeze()
 elif sys.argv[1]=='test':print('PASS')
 else:worker(int(sys.argv[1]))
