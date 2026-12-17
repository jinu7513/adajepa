from paths17 import *
import tempfile,copy,shutil,signal,threading
import joint17, handover17 as ho
import zero17 as z
assert hasattr(signal,'pidfd_send_signal') and hasattr(os,'pidfd_open')
def check():
 jobs=load(A17/'joint.json');former=load(old/manifest.name)
 assert len(jobs)==len({j['id'] for j in jobs})==len({j['completion'] for j in jobs})==30
 for j in former:
  updated=next(x for x in jobs if x['id']==j['id'])
  assert all(v==updated[k] for k,v in j.items() if k!='priority')
 assert [j['id'] for j in jobs[16:]]==[j['id'] for j in former if j['id'] in {x['id'] for x in jobs[16:]}]
 assert len(jobs[16:])==14
 assert all((L/'train.py').is_file() and Path(j['command'][2]).exists() for j in jobs)
 models=[f'{a}{k}' for a in 'DC' for k in range(8)]+['S0','S6','S7']
 inv=[]
 for i in range(3):
  for m in models:
   p=z.n.cp(m,i)
   assert p.exists() or any(Path(j['completion']).parent==p.parent.parent for j in jobs)
   inv.append(dict(model=m,seed=i,path=str(p),exists=p.exists()))
 assert len(set(d['path'] for d in inv))==57
 # Run the actual ordered worker under temporary locks with fake CPU-only commands.
 for gpu in [1,2]:
  with tempfile.TemporaryDirectory(dir=A17) as tmp:
   root=Path(tmp);sim=joint17.module17()
   expected=[j['id'] for j in jobs if j.get('lane')==gpu]
   sample=copy.deepcopy(jobs[4:])
   for j in sample:
    p=root/(j['id']+'.json');j['completion']=str(p)
    j['command']=[P,'-c',f"import json;open({str(p)!r},'w').write(json.dumps(dict(state='complete')));open('order','a').write({j['id']!r}+'\\n')"];j['cwd']=tmp
   dump(root/'example_jobs.json',sample)
   sim.update(QUEUE=root,LOCKROOT=root,gpu_free=lambda gpu:True,time=type('Time',(),dict(time=time.time,sleep=lambda t:time.sleep(.004))))
   sim['worker'](gpu,'medium');sim['worker'](gpu,'medium')
   actual=(root/'order').read_text().splitlines()
   assert actual[:6]==expected and len(set(actual))==len(actual)==26
   print('worker',gpu,'first six',expected,'steal and resume passed')
 v=z.preview();print('live',v['current'],v['ready_order'][:10])
 assert v['current']==['P50_0_train'] and v['ready_order'][:2]==['C6_1_default','C6_1_redBlock']
 assert z.n.released() and len(set(z.n.ev.episodes))==48 and len(z.n.ev.tasks)==50
 assert z.n.runner.__file__==str(T/'runner.py')
 for j in z.r.Q['jobs']:
  if j['kind']=='fit':z.resolve(j['model'],load(Y/'fit_specs.json')[j['model']]['command'])
 for p,h in z.r.Q['pins'].items():assert digest(p)==h,p
 for p,h in z.n.ev.proto['pins'].items():
  if not p.startswith(str(B)+'/') or p.endswith(('runner.py','.pkl')):assert digest(p)==h,p
 for p in [B/f'.shared-eval-gpu{k}.lock' for k in range(3)]+[B/f'.worker-gpu{k}.lock' for k in range(3)]+[D17/'.worker1.lock',D17/'.worker2.lock',V/'.reviewer.lock',Z/'.worker.lock']:
  with contextlib.ExitStack() as s:
   try:lock17(s,p)
   except BlockingIOError:pass
   else:raise RuntimeError('unexpected free lock '+str(p))
 # Simulate all six completions for metadata planning only, no writes to legacy queues.
 n=z.n;g=n.plan.__globals__;tmpq=copy.deepcopy(n.Q)
 orig=g.copy()
 try:
  g.update(ready17=lambda d:True,cp=lambda m,i=0:Path(__file__),folder=lambda m,i=0:Z/'fits/S6',ev=type('ev',(),dict(checkpoint=lambda m,i:m+str(i),colors=n.ev.colors,proto=n.ev.proto)))
  g['Q']=tmpq
  # Original C0 reservation provider and new dependencies both see the same completions.
  g['folder']=lambda m,i=0:T/'seed1/C6'
  n.plan()
  keys=[j['key'] for j in tmpq['jobs']]
  assert all(keys.count(d['key'])==1 for d in z.policy['dependencies'])
  print('all 18 dependencies materialize exactly once')
 finally:g.update(orig)
 for k,r in load(A17/'owners.json').items():assert ho.identity(r['pid'])==r
 dump(A17/'verification.json',dict(time=time.time(),inventory=inv,preview=v,workers_tested=[1,2],deps=18))
if __name__=='__main__':check()
