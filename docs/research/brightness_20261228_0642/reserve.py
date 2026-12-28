from run import *
from queue27 import job
lockplan();check()
queue=O/'queue.json'
def make(m,k):
 kind=name(m,k).split('_')[-1]
 args=[sys.executable,str(here/'run.py'),m,str(k)]
 files=[here/v for v in ['PLAN.md','pilot.py','run.py','preflight.json']]+[X/'colors.csv',p.ck(m),p.run(m)/'hydra.yaml',L/'plan.py',L/'planning/cem.py',L/'env/pusht/pusht_env.py',Path(p.__file__),M/'runs.csv',O/f'metric_{m}_0.csv']
 j=job(m,0,kind,args,files)
 assert j['id']==name(m,k) and kind not in p.colors
 return j
items=[make(*cell) for cell in cells]
with (O/'brightness.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 original=read(queue);ids=[x['id'] for x in original];extra=[x['id'] for x in items]
 if not any(k in ids for k in extra):
  assert len(set(ids+extra))==len(ids)+4 and all(not target(*x).exists() for x in cells)
  assert not any(rgb.lower() in json.dumps(original).lower() for rgb in paints.values())
  active=[i for i in ids if (O/'jobs'/i/'active.json').exists() and not any((O/'jobs'/i/a).exists() for a in ['done.json','failed.json'])]
  assert active==['C7-SG_1_fit']
  split=ids.index('S7-SG_1_fit')
  assert ids[split-1]=='C7-SG_1_redBlock' and not (O/'jobs'/ids[split]).exists()
  backup=O/'brightness_queue_before.json'
  if not backup.exists():save(backup,original)
  assert read(backup)==original==read(queue)
  updated=original[:split]+items+original[split:]
  save(queue,updated)
  assert read(queue)==updated and [x for x in updated if x['id'] not in extra]==original
  write(M/'reservations.csv',[{k:j[k] for k in ['id','model','seed','kind']} for j in updated])
  save(here/'admission.json',dict(before=ident(original),after=ident(updated),time=stamp(),sequence=[x['id'] for x in updated[ids.index(active[0]):split+5]],backup=str(backup)))
 assert [v for v in read(queue) if v['id'] in extra]==items
 print(read(here/'admission.json')['sequence'])
