"""Companion dispatcher. Never edits the training manifests."""
from protocol import *
import fcntl,contextlib,traceback
queue=E/'queue.json'
def pending_replications():
 jobs={j['key']:j['state'] for j in read(N/'manifest.json')['jobs']}
 for d in read(W/'priority17/policy.json')['dependencies']:
  if d['kind'] not in colors:continue
  if jobs.get(d['key']) in ('queued','running'):return True
  if d['key'] not in jobs and (folder(d['model'],d['seed'])/'complete.json').exists():return True
 return False
def check_duplicate():
 keys={(j['model'],j['kind'],j['seed']) for p in (N/'manifest.json',V/'review.json') for j in read(p)['jobs']}
 keys.update((j['model'],j['kind'],j['seed']) for j in read(W/'priority17/policy.json')['dependencies'])
 keys.update((r['model'],r['color'],int(r['seed'])) for r in rows(N/'cells.csv'))
 for j in reservations():
  if (j['model'],j['color'],0) in keys:raise ValueError('External reservation or result '+j['id'])
def commit(state):
 save(queue,dict(state=state,pid=os.getpid(),updated=n.stamp(),jobs=jobs))
def admit(j):
 m,c=j['model'],j['color']
 with contextlib.ExitStack() as stack:
  lock=stack.enter_context((B/'.shared-eval-gpu0.lock').open('a'))
  fcntl.flock(lock,fcntl.LOCK_EX)
  try:fd=n.lock(stack,B/'.worker-gpu0.lock')
  except BlockingIOError:return False
  if pending_replications() or not n.free():return False
  check_duplicate()
  assert shutil.disk_usage(E).free>15*1024**3
  root=E/j['id']
  p=root/f"attempt{j['attempts']+1}"
  p.mkdir(parents=True,exist_ok=False)
  cmd=command(m,c,p)
  save(p/'job.json',dict(**j,cmd=cmd))
  j.update(state='running',attempts=j['attempts']+1,path=str(p));commit('running')
  with (p/'planner.log').open('a') as log:
   subprocess.run([sys.executable,str(N/'mapping.py'),n.UUID],env=n.env,check=True,stdout=log,stderr=log)
   assert n.free()
   subprocess.run(cmd,cwd=L,env=n.env,pass_fds=(lock.fileno(),fd),stdout=log,stderr=log,check=True)
 return True
def finish(j):
 x=validate(j['model'],j['color'],Path(j['path']),j['checkpoint'])
 j.update(state='verified',success=int(x.sum()),finished=n.stamp());commit('validated')
def main():
 global jobs
 owner=(E/'dispatch.lock').open('a')
 fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
 preflight();check_duplicate()
 jobs=read(queue)['jobs'] if queue.exists() else [dict(**r,state='reserved' if r['stage']=='primary' else 'deferred',attempts=0) for r in reservations()]
 assert len(set(j['id'] for j in jobs))==len(jobs)==8
 for r,j in zip(reservations(),jobs):
  assert all(j[k]==v for k,v in r.items())
  if j['state']=='running':
   with (B/'.shared-eval-gpu0.lock').open('a') as l:
    fcntl.flock(l,fcntl.LOCK_EX)
   try:finish(j)
   except Exception:j['state']='reserved' if j['attempts']<2 else 'blocked'
 while True:
  for j in jobs[:4]:
   m=j['model']
   if j['state']=='reserved' and ready(m):
    h=sha(ck(m))
    assert h==read(K/'retained'/m/'model_5.json')['hash']
    assert ev.OC.load(run(m)/'hydra.yaml').env.dataset.normalize_action
    j.update(checkpoint=h,state='queued')
  todo=[j for j in jobs if j['state']=='queued']
  if all(j['state']=='verified' for j in jobs[:4]):
   for j in jobs[4:]:
    j.update(state='prepared',checkpoint=sha(ck(j['model'])),cmd=command(j['model'],'violet',E/j['id']/'attempt1'))
   commit('primary_complete');return
  if not todo or pending_replications():
   commit('waiting_dependencies');time.sleep(30);continue
  j=todo[0];commit('waiting_gpu0_boundary')
  try:
   preflight()
   assert sha(ck(j['model']))==j['checkpoint']
   if not admit(j):time.sleep(10);continue
   finish(j)
  except Exception:
   traceback.print_exc()
   j['state']='queued' if j['attempts']==1 and not (Path(j['path'])/'logs.json').exists() else 'blocked'
   commit('review_error');time.sleep(30)
if __name__=='__main__':main()
