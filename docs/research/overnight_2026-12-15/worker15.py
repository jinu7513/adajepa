from status15 import *
import fcntl,traceback,contextlib
import eval15 as ev
from setup15 import fits,spec,config,normalized,expected,runner,counts
P=sys.executable
M=N/'manifest.json'
source=read('resolved.json')
Q=read(M) if M.exists() else dict(jobs=[],created=stamp())
Q.update(pid=os.getpid(),state='initializing')
env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID,CUDA_DEVICE_ORDER='PCI_BUS_ID',WANDB_MODE='offline',ADAJEPA_QUEUE_OWNS_GPU='1',DATASET_DIR=str(Path(spec('S6')['row']['data_root']).parent))
def update(state=None,note=None,pack=False):
 if state:Q.update(state=state)
 if note is not None:Q.update(note=note)
 Q.update(updated=stamp());save(M,Q);morning(Q)
 if pack:snapshot()
def lock(stack,p):
 f=stack.enter_context(p.open('a'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);return f.fileno()
def released():
 p=read(J/'progress.json')
 if p['complete']!=40 or p['validated_new_tasks']!=2000:return False
 targets=read(J/'active_seed100.json');assert targets['source_protocol']==sha(J/'protocol.json')
 return len(targets['new_cells'])==40 and all(read(ev.deploy.B/'joint_deployment_20261214'/x/'complete.json')['state']=='complete' for x in targets['new_cells']) and len(rows(J/'cells.csv'))==60
def smi(query):
 return subprocess.check_output(['nvidia-smi','-i','0',query,'--format=csv,noheader,nounits'],text=True).strip()
def free():
 uid,used,util=map(str.strip,smi('--query-gpu=uuid,memory.used,utilization.gpu').split(','))
 assert uid==UUID
 return not smi('--query-compute-apps=pid') and int(used)<1024 and int(util)<10
def current():
 return {(r['model'],int(r['seed']),r['color']):r for r in rows('cells.csv')}
def plan():
 existing=current();old={j['key']:j for j in Q['jobs']};jobs=[]
 def add(m,i,k):
  key=f'{m}_{i}_{k}';p=cp(m,i);fit=k=='train'
  ck=source['fits'][m]['row']['initialization_sha256'] if fit else ev.checkpoint(m,i) if p.exists() else 'pending:'+ident(source['fits'][m])
  cfg=source['fits'][m] if m in fits else sha(folder(m,i)/'hydra.yaml')
  cohort=sha('tasks.csv') if k in ev.colors else 'matched-H1-270' if k=='diagnose' else 'TRAIN'
  h=ident([cfg,k,i,ck,cohort,ev.proto['settings'],source['train_script'],source['pair_script']])
  j=dict(key=key,id=h,model=m,seed=i,kind=k,cohort=cohort,checkpoint=ck,config=ident(cfg),state='queued',hours=23.2 if fit else .07 if k=='diagnose' else .27,attempts=0)
  if key in old and old[key]['id']==h:j=old[key]
  if (m,i,k) in existing and j['state']!='complete':j.update(state='reused',result=existing[m,i,k]['percent'])
  jobs.append(j)
 available=[(m,i) for i in range(3) for m in ('S0','C0') if i==0 or (folder(m,i)/'complete.json').exists() and cp(m,i).exists()]
 for c in ev.colors[:3]:
  for m,i in available:add(m,i,c)
 for m,i in available:
  if i:add(m,i,'diagnose')
 for m in fits:
  add(m,0,'train');add(m,0,'diagnose');add(m,0,'default');add(m,0,'redBlock')
 for c in ev.colors[3:]:
  for m,i in available:add(m,i,c)
 assert len({j['id'] for j in jobs})==len(jobs)
 Q['jobs']=jobs
def refresh(mech=False,inventory=False):
 for file in (['eval15.py','interactions.py'] if inventory else [])+(['mechanism.py'] if mech else [])+['report15.py']:
  with open('logs/refresh','a') as log:subprocess.run([P,file],stdout=log,stderr=subprocess.STDOUT,check=True)
def checkfit(m):
 assert normalized(config(m))==expected(m)
 for e in [3,5]:
  info=runner.validate_checkpoint(folder(m)/f'checkpoints/model_{e}.pth',e);assert info['optimizer_steps']==61929*e
 assert all(r['n']==1981721 for r in counts(m))
 return info
def execute(j,fds):
 m,i,k=j['model'],j['seed'],j['kind'];d=folder(m,i);h=j['id'];root=Z/'eval'/h
 if k=='train':
  assert i==0 and m in fits and source['fits'][m]==spec(m)
  assert sha('train15.py')==source['train_script'] and sha('pair15.py')==source['pair_script']
  for path,s in source['pins'].items():assert sha(path)==s,path
  if m.startswith('P'):
   test=read('pair_test.json');assert read('smoke.json')['passed'] and test['passed'] and test['script']==sha('pair15.py')
  if m=='S6' and (B/'paper_b_s6_seed0/S6/checkpoints').exists():raise ValueError('external S6 reservation')
  d.mkdir(parents=True,exist_ok=True);runner.immutable(d/'job15.json',dict(id=h,spec=spec(m)))
  if cp(m).exists():return checkfit(m)
  latest_ck=d/'checkpoints/model_latest.pth'
  if latest_ck.exists():
   import torch
   z=torch.load(latest_ck,map_location='cpu',weights_only=False)
   assert z['rng_state'] and z['encoder_optimizer'] and z['predictor_optimizer'] and z['optimizer_steps']>0
   del z
  cmd=spec(m)['args']
 elif k=='diagnose':
  assert j['checkpoint']==sha(cp(m,i));cmd=[P,str(N/'features.py'),m,str(i)]
 else:
  assert j['checkpoint']==sha(cp(m,i))
  for path,s in ev.proto['pins'].items():
   if not path.startswith(str(B)+'/') or path.endswith(('runner.py','.pkl')):assert sha(path)==s,path
  out=root/f"attempt{j['attempts']}";out.mkdir(parents=True,exist_ok=False)
  cmd=ev.runner(k).command(str(d),k,100,out);save(out/'job.json',dict(**j,cmd=cmd))
 assert released() and free() and shutil.disk_usage(Z).free>15*1024**3
 with open(j['log'],'a') as log:
  subprocess.run([P,'mapping.py',UUID],env=env,check=True,stdout=log,stderr=log)
  assert free()
  proc=subprocess.Popen(cmd,cwd=L,env=env,stdout=log,stderr=log,pass_fds=tuple(fds))
  j.update(child=proc.pid,command=cmd);update('running')
  while proc.poll() is None:
   try:proc.wait(timeout=45)
   except subprocess.TimeoutExpired:update()
  if proc.returncode:raise RuntimeError(f'child rc={proc.returncode}')
 if k=='train':return checkfit(m)
 if k=='diagnose':
  f=Z/f'{m}_{i}.npz';info=read(f.with_suffix('.json'));assert sha(f)==info['cache'] and j['checkpoint']==info['checkpoint'];return info
 x=ev.verify(m,i,k,out);assert sha(cp(m,i))==j['checkpoint']
 rec=dict(model=m,seed=i,color=k,output=str(out),checkpoint=j['checkpoint'],percent=x.mean()*100)
 save(root/'verified.json',rec);return rec
def main():
 with contextlib.ExitStack() as singleton:
  own=lock(singleton,Z/'.worker.lock')
  for j in Q['jobs']:
   if j['state']=='running':j.update(state='queued' if j['attempts']<2 else 'failed',result='worker interrupted')
  for j in Q['jobs']:
   if j['state']!='complete':continue
   m,i,k=j['model'],j['seed'],j['kind']
   if k=='train':assert sha(cp(m))==j['result']['sha256']
   elif k=='diagnose':assert sha(Z/f'{m}_{i}.npz')==j['result']['cache']
   else:assert ev.verify(m,i,k,Path(j['result']['output'])).mean()*100==j['result']['percent']
  plan();update('waiting_existing_deployment','GPU 0은 기존 배포 완료 및 잠금 해제 후에만 사용',True)
  # Finish interrupted CPU cache production without ever starting a second producer.
  prior=Path('/proc/2989617/cmdline')
  last=len(list(Z.glob('*_?.json')))
  while prior.exists() and b'features.py' in prior.read_bytes() and not released():
   time.sleep(45)
   size=len(list(Z.glob('*_?.json')))
   if size>=last+4:
    try:refresh(True);last=size
    except Exception as e:Q.setdefault('analysis_errors',[]).append(str(e))
    update(pack=True)
   else:update()
  if not released():
   with open('logs/features_resume','a') as log:
    proc=subprocess.Popen(['nice','-n','15','ionice','-c3',P,'features.py'],stdout=log,stderr=log,pass_fds=(own,))
    while proc.poll() is None:
     try:proc.wait(timeout=45)
     except subprocess.TimeoutExpired:update()
    if proc.returncode:Q.setdefault('analysis_errors',[]).append('CPU cache producer failed')
  try:refresh(True)
  except Exception as e:Q.setdefault('analysis_errors',[]).append(str(e))
  update(pack=True)
  while not released():time.sleep(60);update()
  update('validating_reference')
  refresh(True,True);assert len([r for r in rows('cells.csv') if r['model'] in ('S7','C7','D7','D0')])==60
  while True:
   plan()
   for j in Q['jobs']:
    if j['state']=='queued' and j['kind']!='train' and not cp(j['model'],j['seed']).exists():
     if any(u['model']==j['model'] and u['kind']=='train' and u['state'] in ('failed','blocked') for u in Q['jobs']):j.update(state='blocked',result='missing trained checkpoint')
   j=next((v for v in Q['jobs'] if v['state']=='queued'),None)
   if not j:break
   with contextlib.ExitStack() as stack:
    try:
     fds=[own]+[lock(stack,B/f'.{k}-gpu0.lock') for k in ('shared-eval','worker')]
     if j['model']=='S6':fds.append(lock(stack,B/'paper_b_s6_seed0/.worker.lock'))
     if not free():raise BlockingIOError()
    except BlockingIOError:
     stack.close();update('waiting_gpu');time.sleep(45);continue
    j.update(state='running',started=time.time(),attempts=j['attempts']+1)
    j['log']=str(N/'logs'/f"{j['key']}.{j['attempts']}.log");update('admitted','')
    try:
     j.update(result=execute(j,fds),state='complete',finished=stamp())
    except Exception as e:
     msg=traceback.format_exc();print(msg,flush=True)
     transient=re.search('temporar|timeout|timed out|resource busy|input/output|cuda.*busy|rc=-9|connection reset|out of memory',msg+latest(Path(j['log'])),re.I)
     j.update(result=msg[-500:],state='queued' if transient and j['attempts']<2 else 'failed',finished=stamp())
    update('postprocess',pack=True)
   if j['state']=='complete':
    try:refresh(j['kind']=='diagnose',j['kind'] in ev.colors)
    except Exception as e:
     Q.setdefault('analysis_errors',[]).append(str(e));update('analysis_error',str(e),True)
   update('checking_queue',pack=True)
  update('queue_ended','실패 및 차단 건과 별도로 검증된 결과만 사용',True)
if __name__=='__main__':
 try:main()
 except BlockingIOError:raise
 except Exception:
  update('worker_error',traceback.format_exc()[-500:],True);raise
