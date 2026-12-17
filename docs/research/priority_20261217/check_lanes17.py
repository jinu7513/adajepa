"""Use two actual selector processes and disposable CPU children. Exercise stealing, locks and second invocation."""
from paths17 import *
import multiprocessing as mp,tempfile,types
from joint17 import module17
def worker(root,gpu):
 sim=module17()
 sim.update(QUEUE=root,LOCKROOT=root,gpu_free=lambda gpu:True,time=types.SimpleNamespace(time=time.time,sleep=lambda t:time.sleep(.005)))
 sim['worker'](gpu,'medium')
def run():
 with tempfile.TemporaryDirectory(dir=A17) as d:
  root=Path(d)
  sample=load(A17/'joint.json')[4:]
  for j in sample:
   p=root/(j['id']+'.json');j['completion']=str(p)
   j['command']=[P,'-c',f"""import os,time,json
from pathlib import Path
gpu=os.environ.pop('CUDA_VISIBLE_DEVICES')
p=Path({str(p)!r})
s=json.loads((p.parent/'jobs'/p.stem/'status.json').read_text())
assert int(gpu)==s['gpu'] and s['pid']==os.getppid()
with (p.parent/'trace').open('a') as f:print(gpu,p.stem,file=f)
time.sleep(.55 if gpu=='2' else .001)
with p.open('x') as f:json.dump(dict(state='complete'),f)
"""]
   j['cwd']=d
  dump(root/'cpu_jobs.json',sample)
  for _ in range(2):
   procs=[mp.Process(target=worker,args=(root,i)) for i in (1,2)]
   for p in procs:p.start()
   for p in procs:p.join(20);assert p.exitcode==0
   events=[s.split() for s in (root/'trace').read_text().splitlines()]
   assert len(events)==len({s[1] for s in events})==26
   assert all(load(root/'jobs'/j['id']/'status.json')['state']=='complete' for j in sample)
   for g in (1,2):
    lane=[j['id'] for j in sample if j.get('lane')==g]
    dispatch=[s for gpu,s in events if gpu==str(g)]
    assert dispatch[0]==lane[0]
    if g==1:assert dispatch[:6]==lane and any(q.get('lane')==2 and q['id'] in dispatch for q in sample)
  print('PASS simultaneous scheduling, work stealing, 26 unique completions and no repeats')
if __name__=='__main__':run()
