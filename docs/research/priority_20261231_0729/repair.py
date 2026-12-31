from base31 import *
def audit():
 r=frozen();p.preflight();lockplan()
 q=read(queue);pin=M/'runs.csv';archive=work/'runs_f35b287.csv'
 archive.write_bytes(subprocess.check_output(['git','show','f35b287:docs/research/'+M.name+'/runs.csv'],cwd=here))
 def relevant(f):return sorted(tuple(t.values()) for t in rows(f) if t['model'] in ('C7','S7') and t['seed']=='0' and t['color'] in set(map(str,palette)))
 assert relevant(archive)==relevant(pin) and relevant(pin)
 output=[];hashed={}
 for a,x in zip(matrix,r['matrix']):
  j,=[t for t in q if t['id']==name(*a)]
  d=root(*a)
  assert j['model']==a[0] and j['seed']==a[1] and cmd(*a)==x['command'] and cfg(*a)==x['config']
  for f,h in j['pins'].items():
   z=archive if f==str(pin) else Path(f)
   if z not in hashed:hashed[z]=sha(z)
   assert hashed[z]==h,z
  pilot=a in matrix[:8]
  if pilot:
   err=read(d/'failed.json');assert set(t.name for t in d.iterdir())=={'failed.json'} and err['error'].strip().endswith('AssertionError: '+str(pin))
   save(work/(j['id']+'_original.json'),err)
  else:assert not d.exists()
  output.append(dict(id=j['id'],key=x['key'],stage='pre-launch pin check' if pilot else 'reserved',original_error='runs.csv hash' if pilot else '',pins=len(j['pins']),planner_started=False))
 parity=[read(work/f'parity{g}.json') for g in (1,2)]
 assert all(t['matrix']==r['matrix_hash'] and t['expected']==t['actual'] for t in parity)
 assert guard()
 save(O/'four36_red_gpu.json',parity[0])
 write(here/'repair_audit.csv',output)
 save(here/'repair.json',dict(time=stamp(),registration=read(manifest)['time'],matrix=r['matrix_hash'],queue=sha(queue),snapshot=sha(archive),live=sha(pin),relevant_rows=len(relevant(pin)),parity=parity))
def run(g):
 r=frozen();parity=read(work/f'parity{g}.json')
 assert parity['matrix']==r['matrix_hash'] and parity['actual']==parity['expected'] and parity['gpu_uuid']==uuid(g)
 for a in matrix:
  if not guard():break
  d=root(*a);id0=name(*a);x=r['matrix'][matrix.index(a)]
  with (work/(id0+'.lock')).open('a') as own:
   try:fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   if (d/'done.json').exists() or (d/'started').exists():continue
   if a in matrix[:8]:
    assert read(d/'failed.json')==read(work/(id0+'_original.json'))
   else:assert not d.exists()
   with lease(g) as opts:
    assert guard() and read(here/'repair.json')['queue']==sha(queue)
    j,=[j for j in read(queue) if j['id']==id0]
    for f,h in j['pins'].items():assert sha(work/'runs_f35b287.csv' if f==str(M/'runs.csv') else f)==h,f
    assert sha(cp(*a[:2]))==x['checkpoint'] and cfg(*a)==x['config'] and cmd(*a)==x['command']
    d.mkdir(exist_ok=True)
    if (d/'failed.json').exists():(d/'failed.json').rename(d/'prelaunch_failure.json')
    opts['pass_fds']+= (own.fileno(),)
    save(d/'job.json',x);put(d/'started',stamp());print(stamp(),id0,g,flush=True)
    try:
     with (d/'log').open('a') as log:
      child=subprocess.Popen(cmd(*a),stdout=log,stderr=log,**opts)
      save(d/'active.json',dict(pid=child.pid,gpu=g,cmd=cmd(*a),time=stamp()))
      assert child.wait()==0
     data=record(a,d);write(d/'tasks.csv',data)
     save(d/'verified.json',dict(key=x['key'],hash=sha(d/'tasks.csv'),count=sum(t['success'] for t in data),time=stamp()))
     save(d/'done.json',dict(result=dict(exit=0),finished=stamp()))
    except Exception:
     save(d/'failed.json',dict(time=stamp(),error=traceback.format_exc()));raise
if __name__=='__main__':
 if sys.argv[1]=='audit':audit()
 else:run(int(sys.argv[1]))
