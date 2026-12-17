"""One GPU0 owner across the two legacy manifests. All new dispatches use native execution and validation."""
from plan17 import *
import traceback,types
policy=load(A17/'policy.json')
assert policy==layout()
sys.path[:0]=[str(N),str(Y)]
os.chdir(N)
import worker15 as n
import queue_follow as r
os.chdir(N)
r.Q=load(r.M)
def replace(fn,changes,extra):
 import inspect
 text=inspect.getsource(fn)
 for before,after in changes:
  assert text.count(before)==1,before
  text=text.replace(before,after)
 g=fn.__globals__;g.update(extra)
 exec(compile(text,'priority17_'+fn.__name__,'exec'),g)
def ready(d):
 m,i=d['model'],d['seed']
 p=n.folder(m,i)/'complete.json'
 if not p.exists():return False
 v=load(p)
 return (v['state']=='complete' and v['model']==m and v['training_seed']==i and
         v['checkpoints']['5']['optimizer_steps']==309645 and n.cp(m,i).exists())
def resolve(m,cmd):
 if m not in ['C7-SG','S7-SG','C7-ref','S7-ref']:return cmd
 q=load(W/'paper_b_v4_0332'/f'{m}.spec.json')
 assert q['old']==digest(Y/'train_follow.py') and q['launcher']==digest(F/'launcher_v4.py') and q['observer']==digest(F/'instrument.py')
 assert q['command']==[cmd[0],str(F/'launcher_v4.py'),*cmd[2:]]
 return q['command']
def reserved(fds):
 for p,fd in zip([Z/'.worker.lock',V/'.reviewer.lock',B/'.shared-eval-gpu0.lock',B/'.worker-gpu0.lock'],fds,strict=True):
  assert os.path.samefile(p,f'/proc/self/fd/{fd}')
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 return load(n.M)['pid']==load(r.M)['pid']==os.getpid()
replace(n.plan,[("if m in fits else sha","if m in fits and i==0 else sha"),
 (" assert len({j['id']",""" for dep in extra_deps:
  if ready17(dep) and not any(j['key']==dep['key'] for j in jobs):
   add(dep['model'],dep['seed'],dep['kind'])
 assert len({j['key'] for j in jobs})==len(jobs)
 assert len({j['id']""")],dict(extra_deps=policy['dependencies'],ready17=ready))
replace(r.execute,[("read(N/'manifest.json')['state']=='queue_ended'","owner17(fds)"),('   proc=subprocess.Popen(cmd,',"""   if k=='fit':cmd=resolve17(m,cmd)
   proc=subprocess.Popen(cmd,""")],dict(owner17=reserved,resolve17=resolve))
def schedule():
 os.chdir(N)
 n.plan()
 pairs=order17(n.Q['jobs'],r.Q['jobs'],policy)
 for who,mod in [('night',n),('review',r)]:
  mod.Q['jobs']=[j for t,j in pairs if t==who]
 return pairs
def publish(state):
 os.chdir(N);n.update(state,'priority17')
 os.chdir(Y);r.update(state);os.chdir(N)
def preview():
 jobs=schedule()
 done={d['key'] for d in n.Q['jobs']}
 return dict(current=[label(t,j) for t,j in jobs if j['state']=='running'],
             ready_order=[label(t,j) for t,j in jobs if j['state']=='queued'],
             awaiting=[d['key'] for d in policy['dependencies'] if d['key'] not in done])
def restore_eval(j):
 # A completed evaluation can precede both its marker and the queue update.
 if j['kind'] not in n.ev.colors or not j['attempts']:return False
 m,i,k=j['model'],j['seed'],j['kind']
 root=Z/'eval'/j['id'];marker=root/'verified.json'
 if not root.exists():return False
 prior=load(marker) if marker.exists() else None
 expected=dict(model=m,seed=i,color=k,checkpoint=j['checkpoint'])
 if prior and any(prior.get(key)!=v for key,v in expected.items()):
  raise ValueError('Mismatched verified deployment '+j['key'])
 for out in sorted(root.glob('attempt*'),reverse=True):
  if not (out/'job.json').exists():continue
  job=load(out/'job.json')
  if any(job.get(key)!=j[key] for key in ('id','key','cohort','checkpoint','model','seed','kind')):continue
  try:obs=n.ev.verify(m,i,k,out)
  except Exception:
   if prior:raise
   continue
  if len(obs)!=50 or digest(n.cp(m,i))!=j['checkpoint']:raise ValueError('Invalid deployment cohort or checkpoint')
  rec=dict(**expected,output=str(out),percent=obs.mean()*100)
  if prior and (Path(prior['output']).resolve()!=out.resolve() or prior['percent']!=rec['percent']):
   raise ValueError('Conflicting evaluation results')
  if not prior:dump(marker,rec)
  j.update(state='complete',result=rec,finished=n.stamp(),recovered=True)
  return True
 if prior:raise ValueError('Unverifiable deployment marker')
 return False
def main():
 with contextlib.ExitStack() as own:
  roots=[lock17(own,x) for x in [Z/'.worker.lock',V/'.reviewer.lock']]
  assert n.released()
  recovered=False
  for mod in (n,r):
   mod.Q=load(mod.M);mod.Q["pid"]=os.getpid()
   for j in mod.Q['jobs']:
    if mod is n and j['state'] in ('queued','running','blocked') and j['attempts']:
     try:
      if restore_eval(j):
       recovered=True;continue
     except Exception:
      j.update(state="blocked",result=traceback.format_exc()[-500:]);continue
    if j['state']=='running':
     assert not Path('/proc/'+str(j.get('child',-1))).exists()
     j['state']='queued' if j['attempts']<2 else 'blocked'
  os.chdir(N)
  if recovered or any(j['state']=='complete' and j['kind'] in n.ev.colors and (j['model'],j['seed'],j['kind']) not in n.current() for j in n.Q['jobs']):
   n.refresh(False,True)
  while True:
   jobs=schedule()
   pending=[(t,j) for t,j in jobs if j['state']=='queued']
   waiting=[d for d in policy['dependencies'] if not ready(d)]
   dump(A17/'dispatch0.json',dict(time=time.time(),order=[label(*x) for x in pending],waiting=[x['key'] for x in waiting]))
   if not pending:
    if waiting:
     publish('waiting_dependencies');time.sleep(120);continue
    publish('queue_ended');return
   t,j=pending[0];m=j['model'];k=j['kind'];i=j['seed']
   if t=='review' and k=='offline' and not any(u['kind']=='fit' and u['model']==m and u['state']=='verified' for u in r.Q['jobs']):
    j.update(state='blocked',result='Missing verified fit');publish('blocked_dependency');continue
   if t=='night' and k!='train' and not n.cp(m,i).exists():
    j.update(state='blocked',result='Missing trained checkpoint');publish('blocked_dependency');continue
   with contextlib.ExitStack() as s:
    try:
     fds=roots+[lock17(s,B/f'.{key}-gpu0.lock') for key in ['shared-eval','worker']]
     if m=='S6':fds.append(lock17(s,B/'paper_b_s6_seed0/.worker.lock'))
     if not n.free():raise BlockingIOError()
    except BlockingIOError:
     s.close();publish('waiting_gpu');time.sleep(45);continue
    j.update(state='running',started=time.time(),attempts=j['attempts']+1)
    folder=N if t=='night' else Y
    j['log']=str(folder/'logs'/f"{label(t,j)}.{j['attempts']}.priority17.log")
    publish('admitted');os.chdir(folder)
    try:
     if t=='night':j.update(result=n.execute(j,fds),state='complete',finished=n.stamp())
     else:
      r.execute(j,fds);j.update(state='verified',result='checked',finished=n.stamp())
    except Exception:
     msg=traceback.format_exc();print(msg,flush=True)
     transient=n.re.search('temporar|timeout|timed out|resource busy|input/output|cuda.*busy|rc=-9|connection reset|out of memory',msg+n.latest(Path(j['log'])),n.re.I)
     j.update(result=msg[-500:],state='queued' if transient and j['attempts']<2 else 'blocked',finished=n.stamp())
    publish('postprocess')
   if t=='night' and j['state']=='complete':
    try:n.refresh(k=='diagnose',k in n.ev.colors)
    except Exception:
     msg=traceback.format_exc();print(msg,flush=True);n.Q.setdefault('analysis_errors',[]).append(msg[-600:])
   publish('checking_queue')
if __name__=='__main__':
 if sys.argv[1:]==['--run']:main()
 else:
  v=preview()
  for j in r.Q['jobs']:
   if j['kind']=='fit':resolve(j['model'],load(Y/'fit_specs.json')[j['model']]['command'])
  print(json.dumps(v,indent=2))
