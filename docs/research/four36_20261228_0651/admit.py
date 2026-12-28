from run36 import *
from queue27 import job
def inventory():
 r=frozen();lockplan();p.preflight()
 assert len(rows(home/'references.csv'))==900 and len(rows(home/'h1.csv'))==54
 assert set(read(home/'configs.json'))=={name(*a) for a in matrix}
 assert all(len(x)==100 for x in read(home/'images.json').values())
 for m in models:
  s=rows(home/f'smoke_{m}.csv')
  assert {(x['model'],int(x['color'])) for x in s}=={(m,k) for k in palette} and all(math.isfinite(float(x['loss'])) for x in s)
 items=[]
 for a,x in zip(matrix,r['matrix'],strict=True):
  m,i,k=a
  assert name(*a)==x['id'] and cmd(*a)==x['command'] and cfg(*a)==x['config'] and ident(cfg(*a))==read(home/'configs.json')[name(*a)]
  assert sha(cp(m,i))==x['checkpoint']
  if a in matrix[:8]:continue
  files=[home/f for f in ['PLAN.md','manifest.json','freeze.json','study.py','run36.py','red_gpu.py','configs.json','images.json','parity.json']]+[cp(m,i),path(m,i)/'hydra.yaml',L/'plan.py',L/'models/visual_world_model.py',X/'colors.csv']
  items.append(job(m,i,x['id'].split('_')[-1],[sys.executable,str(home/'run36.py'),m,str(i),str(k)],files))
 return items
def delta(old,items):
 ids={j['id']:j for j in old};assert len(ids)==len(old)
 for m,i,k in matrix[:8]:
  j=ids[name(m,i,k)]
  assert (j['model'],j['seed'],j['argv'][1:])==(m,i,[str(pilots[hue(k)]/'run.py'),m,str(k)])
  for f,h in j['pins'].items():assert sha(f)==h
 new=[]
 for j in items:
  if j['id'] in ids:assert j==ids[j['id']]
  else:
   assert not (O/'jobs'/j['id']).exists()
   assert not any(j['id']==t['id'] for t in read(O/'handover.json'))
   new.append(j)
 assert len(new) in [0,28] and len(set(ids)|{j['id'] for j in new})==len(ids)+len(new)
 return new
if __name__=='__main__':
 items=inventory()
 old=read(queue);extra=delta(old,items);print('dry',len(extra))
 if sys.argv[1]=='apply':
  with (O/'brightness.lock').open('a') as l:
   fcntl.flock(l,fcntl.LOCK_EX)
   assert read(queue)==old and delta(old,items)==extra
   if extra:
    assert sha(queue)==read(manifest)['queue']
    active=[j['id'] for j in old if (O/'jobs'/j['id']/'active.json').exists() and not any((O/'jobs'/j['id']/f).exists() for f in ['failed.json','done.json'])]
    assert active==['C7-SG_1_fit'] and all(not root(*a).exists() for a in matrix)
    assert all((Path('/proc/2193105/fd')/str(i)).resolve()==v for i,v in enumerate([O/'owner.lock',B/'.shared-eval-gpu0.lock',B/'.worker-gpu0.lock'],3))
    backup=O/'four36_queue_before.json'
    if not backup.exists():shutil.copyfile(queue,backup)
    assert sha(backup)==sha(queue) and read(queue)==old
    save(queue,old+extra)
    q=read(queue);assert q==old+extra and delta(q,items)==[]
    save(O/'four36_queue_after.json',q)
    write(M/'reservations.csv',[{k:j[k] for k in ['id','model','seed','kind']} for j in q])
    save(home/'admission.json',dict(time=stamp(),active=active,before=sha(backup),after=sha(queue),original=len(old),backup=backup,added=len(extra),second=0,ids=[x['id'] for x in q]))
   print('second',len(delta(read(queue),items)))
