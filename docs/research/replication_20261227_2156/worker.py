from common27 import *
import protocol as p,fcntl,contextlib,traceback
n=p.n
def launch(j,root,fds):
 m,i,k=j['model'],j['seed'],j['kind']
 d=path(m,i)
 if k in p.colors:
  if any((r['model'],r['seed'],r['color'])==(m,str(i),k) for r in rows(N/'cells.csv')):raise ValueError('duplicate')
  p.preflight()
  p.run=lambda *a:d
  p.ck=lambda *a:d/"checkpoints/model_5.pth"
  h=sha(d/'checkpoints/model_5.pth')
  cmd=p.command(m,k,root)
  if not (root/'job.json').exists():save(root/'job.json',dict(**j,cmd=cmd,checkpoint=h))
  else:assert read(root/'job.json')['checkpoint']==h
 else:
  cmd=j['argv']
  for f,h in j['pins'].items():assert sha(f)==h,f
  if j.get('gate'):
   subprocess.run([sys.executable,str(M/'gate27.py'),'verify'],cwd=M,check=True)
  if k=='fit':assert not (d/'checkpoints/model_5.pth').exists()
 def verify():
  if k in p.colors:
   x=p.validate(m,k,root,h)
   write(root/'tasks.csv',[dict(model=m,seed=i,color=k,**t,success=int(b),checkpoint=h) for t,b in zip(p.ev.tasks,x)])
   return dict(count=int(x.sum()),checkpoint=h)
  if k=='fit':return dict(checkpoint=sha(d/'checkpoints/model_5.pth'))
  return dict(exit=0)
 if (root/'started').exists():return verify() if k in p.colors else (_ for _ in ()).throw(RuntimeError('prior attempt needs review'))
 with (root/'log').open('a') as log:
  subprocess.run([sys.executable,str(N/'mapping.py'),n.UUID],env=n.env,check=True,stdout=log,stderr=log)
  assert n.free()
  put(root/'started',stamp())
  child=subprocess.Popen(cmd,env=n.env,cwd=L if k in p.colors or k=='fit' else M,stdout=log,stderr=log,pass_fds=tuple(fds))
  save(root/'active.json',dict(pid=child.pid,cmd=cmd,time=stamp()))
  assert child.wait()==0,cmd
 return verify()
def main():
 owner=(O/'owner.lock').open('a');fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lockplan();assert read(M/'audit.json')['plan']==sha(M/'PLAN.md')
 while True:
  jobs=read(O/'queue.json')
  assert len(set(j['id'] for j in jobs))==len(jobs)
  for j in jobs:
   root=O/'jobs'/j['id']
   if not (root/'done.json').exists() and not (root/'failed.json').exists():break
  else:return
  root.mkdir(exist_ok=True,parents=True)
  with contextlib.ExitStack() as s:
   try:
    fds=[n.lock(s,B/f'.{a}-gpu0.lock') for a in ['shared-eval','worker']]
    if not n.free() or shutil.disk_usage(O).free<35*1024**3:raise BlockingIOError()
   except BlockingIOError:
    s.close();time.sleep(45);continue
   print(stamp(),j['id'],flush=True)
   try:save(root/'done.json',dict(time_end_recorded_after_result=True,result=launch(j,root,fds),finished=stamp()))
   except Exception:
    save(root/'failed.json',dict(error=traceback.format_exc(),time=stamp()));traceback.print_exc()
if __name__=='__main__':main()
