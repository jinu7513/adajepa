from core02 import *
import time,math,shutil
spec02=here02/'registration.json'
medium=W/'medium_gate01'
longdir=W/'long_training_20261202'
def pins():
 return {n:sha(here02/n) for n in ('PLAN.md','run02.py','core02.py','stroke02.py','render02.py','images.json','check02.py')}
def freeze02():
 assert not spec02.exists()
 origin=frozen();p.preflight()
 hashes=read(here02/'images.json')
 assert all(len(hashes[k])==100 for k in paints) and len(set(newjobs))==12
 for m,i,c in newjobs:
  assert not dest(m,i,c).exists()
  assert custom(m,i,c)[2:-2]==cmd(m,i,12)[2:-2] and sha(cp(m,i))==refs[m,i,'redBlock']['checkpoint']
 save(spec02,dict(time=stamp(),cells=newjobs,pins=pins(),origin=origin['matrix_hash'],physical=phys,checkpoints={f'{m}_{i}':refs[m,i,'redBlock']['checkpoint'] for m,i,c in newjobs}))
def verify02(m,i,c):
 d=dest(m,i,c);job=read(d/'job.json')
 assert job['command']==custom(m,i,c) and job['registration']==sha(spec02) and job['mode']==c
 assert load(d/'.hydra/config.yaml')==config(m,i,c)
 assert ev.base.physical_targets(d/'plan_targets.pkl')==phys
 assert visual(pickle.load(open(d/'plan_targets.pkl','rb')))==read(here02/'images.json')[c]
 y=ev.base.terminal_outcomes(d)
 logs=list(map(json.loads,(d/'per_iter_logs.json').read_text().splitlines()))
 dist=[r for r in map(json.loads,(d/'logs.json').read_text().splitlines()) if 'mpc/mean_state_dist' in r]
 assert len(logs)==len(dist)==len(rows(d/'adajepa_losses.csv'))
 assert [r['sample_idx'] for r in logs]==sorted(r['sample_idx'] for r in logs) and set(r['sample_idx'] for r in logs)==set(range(50))
 for r,t in zip(logs,dist):
  assert r['step']==t['step'] and r['success']==bool(t['mpc/success_rate'])
  assert all(math.isfinite(v) for z in [r,t] for v in z.values() if isinstance(v,float))
 out=[]
 for j,t in enumerate(ev.tasks):
  b=[r for r in logs if r['sample_idx']==j]
  assert [r['step'] for r in b]==list(range(1,len(b)+1)) and int(b[-1]['success'])==int(y[j])
  out.append(dict(model=m,seed=i,mode=c,**t,success=int(y[j]),replans=len(b),checkpoint=refs[m,i,'redBlock']['checkpoint']))
 return out
def slots():
 if not all((folder(*a)/'done.json').exists() for a in cells):return []
 if not all((medium/f'release_{s}_{i}/verified.json').exists() for s in ['frozen','adaptive'] for i in [100,101,102]):return []
 if shutil.disk_usage(cache02).free<20*1024**3:return []
 st=read(longdir/'jobs/medium_release_v2_D0_seed0/status.json')
 if st['state']=='running':return [g for g in [1,2] if g!=st['gpu']]
 if all(read(medium/f'worker_{g}.json')['status'] in ['threshold missed, hold','complete'] for g in (1,2)):return [1,2]
 return []
def execute02(g,m,i,c):
 d=dest(m,i,c)
 with (longdir/f'.worker{g}.lock').open('a') as ext, (cache02/(d.name+'.lock')).open('a') as lock:
  for f in [ext,lock]:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with lease(g) as opts:
   if g not in slots() or d.exists():return False
   assert read(spec02)['pins']==pins() and frozen()['matrix_hash']==read(spec02)['origin']
   assert sha(cp(m,i))==refs[m,i,'redBlock']['checkpoint']
   opts['pass_fds']+=(ext.fileno(),lock.fileno())
   opts['env'].update(MODE02=c,PYTHONPATH=str(L)+':'+opts['env'].get('PYTHONPATH',''))
   d.mkdir();print(stamp(),g,d.name,flush=True)
   try:
    with (d/'log').open('w') as out:
     child=subprocess.Popen(custom(m,i,c),stdout=out,stderr=out,**opts)
     save(d/'job.json',dict(command=custom(m,i,c),mode=c,gpu=g,pid=child.pid,start=stamp(),registration=sha(spec02)))
     assert child.wait()==0
    data=verify02(m,i,c);write(d/'tasks.csv',data)
    save(d/'done.json',dict(count=sum(t['success'] for t in data),hash=sha(d/'tasks.csv'),end=stamp()))
   except Exception:
    save(d/'failed.json',dict(error=traceback.format_exc(),time=stamp()));raise
   return True
def worker02():
 a=read(spec02);assert a['pins']==pins() and a['origin']==frozen()['matrix_hash']
 assert a['cells']==[list(x) for x in newjobs]
 with (cache02/'worker.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  print(stamp(),'waiting for boundary jobs and PointMaze release checks')
  for job in newjobs:
   d=dest(*job)
   while not (d/'done.json').exists():
    if d.exists():raise RuntimeError('inspect existing incomplete job '+str(d))
    for g in slots():
     try:
      if execute02(g,*job):break
     except BlockingIOError:continue
    else:time.sleep(90)
   assert read(d/'done.json')['hash']==sha(d/'tasks.csv')
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze02()
 elif sys.argv[1]=='worker':worker02()
