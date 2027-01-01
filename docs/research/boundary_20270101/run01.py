from core01 import *
import math
spec=jdir/'registration.json'
def pin():
 return {x.name:sha(x) for x in [jdir/'PLAN.md',jdir/'paint.py',jdir/'core01.py',jdir/'run01.py',jdir/'test.py']}
def freeze():
 assert not spec.exists()
 origin=frozen();p.preflight()
 tests={k:read(temp/(k+'.json')) for k in modes}
 assert len({t['states'] for t in tests.values()})==1
 assert all(t['paint']==sha(jdir/'paint.py') and len(t['images'])==100 for t in tests.values())
 assert tests['jump']==tests['ramp']
 assert len(set(cells))==24
 save(spec,dict(time=stamp(),cells=cells,pins=pin(),tests=tests,origin=origin['matrix_hash'],protocol=phys))
def verify(m,i,s):
 d=folder(m,i,s);k=modes[s]
 assert load(d/'.hydra/config.yaml')==cfg(m,i,k)
 assert ev.base.physical_targets(d/'plan_targets.pkl')==phys
 assert visual(pickle.load(open(d/'plan_targets.pkl','rb')))==read(spec)['tests'][s]['images']
 y=ev.base.terminal_outcomes(d)
 logs=[json.loads(r) for r in (d/'per_iter_logs.json').read_text().splitlines()]
 dist=[r for r in map(json.loads,(d/'logs.json').read_text().splitlines()) if 'mpc/mean_state_dist' in r]
 assert len(logs)==len(dist)==len(rows(d/'adajepa_losses.csv'))
 for r,t in zip(logs,dist):
  assert r['step']==t['step'] and r['success']==bool(t['mpc/success_rate'])
  assert all(math.isfinite(v) for z in [r,t] for v in z.values() if isinstance(v,float))
 old=record((m,i,k),root(m,i,k));prior=list(map(json.loads,(root(m,i,k)/'per_iter_logs.json').read_text().splitlines()))
 out=[]
 for j,t in enumerate(ev.tasks):
  b=[r for r in logs if r['sample_idx']==j];a=[r for r in prior if r['sample_idx']==j]
  assert b and [r['step'] for r in b]==list(range(1,len(b)+1)) and int(b[-1]['success'])==int(y[j])
  if s in ('jump','ramp'):
   for key in ('fresh_feedback_mse_before_update','executed_action_rms','feedback_mse_after_update'):
    assert np.isclose(a[0][key],b[0][key],atol=1e-6,rtol=1e-5),(j,key)
   assert b[0]['success']==a[0]['success']
   f=d/'trace'/(str(t['rollout_and_planner_seed'])+'.jsonl')
   visits={n:c for n,col,c in map(json.loads,f.read_text().splitlines())}
   for n in [25,26,30,50,75]:
    if n<=25*len(b):assert visits[n]>0,(j,n,visits)
  out.append(dict(model=m,seed=i,mode=s,**t,baseline=old[j]['success'],success=int(y[j]),replans=len(b),checkpoint=old[j]['checkpoint']))
 return out
def run(g):
 a=read(spec);assert a['pins']==pin() and a['origin']==frozen()['matrix_hash']
 for m,i,s in cells:
  d=folder(m,i,s);k=modes[s]
  with (temp/(d.name+'.lock')).open('a') as lock:
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if d.exists():continue
   with lease(g) as opts:
    assert pin()==a['pins'] and sha(cp(m,i))==refs[m,i,'redBlock']['checkpoint']
    c=cmd(m,i,k);assert c[1]=='plan.py' and c[-1].startswith('hydra.run.dir=')
    c[1]=str(jdir/'paint.py');c[-1]='hydra.run.dir='+str(d)
    opts['pass_fds']+=(lock.fileno(),)
    opts['env'].update(PAINT01=s,TRACE01=str(d/'trace'),PYTHONPATH=str(L)+':'+opts['env'].get('PYTHONPATH',''))
    d.mkdir();(d/'trace').mkdir()
    print(stamp(),g,d.name,flush=True)
    try:
     with (d/'log').open('w') as out:
      child=subprocess.Popen(c,stdout=out,stderr=out,**opts)
      save(d/'job.json',dict(command=c,mode=s,gpu=g,pid=child.pid,start=stamp(),registration=sha(spec)))
      assert child.wait()==0
     data=verify(m,i,s);write(d/'tasks.csv',data)
     save(d/'done.json',dict(count=sum(t['success'] for t in data),hash=sha(d/'tasks.csv'),end=stamp()))
    except Exception:
     save(d/'failed.json',dict(error=traceback.format_exc(),time=stamp()));raise
if __name__=='__main__':
 if sys.argv[1]=='freeze':freeze()
 else:run(int(sys.argv[1]))
