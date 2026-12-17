"""Exercise the real GPU 0 main loop with disposable manifests and deterministic CPU stand-ins."""
from paths17 import *
import tempfile,shutil,types
import zero17 as z
n,r=z.n,z.r
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
with tempfile.TemporaryDirectory(dir=A17) as d:
 root=Path(d)
 for name in ['night','review','cache','private','device','device/paper_b_s6_seed0','night/logs','review/logs']:
  (root/name).mkdir()
 z.N=n.N=r.N=root/'night';z.Y=r.Y=root/'review'
 z.Z=n.Z=root/'cache';z.V=r.V=root/'private';z.B=root/'device';z.A17=root
 n.M=z.N/'manifest.json';r.M=z.V/'review.json'
 shutil.copy(Y/'train_follow.py',z.Y/'train_follow.py')
 for f in ['tasks.csv','cells.csv']:shutil.copy(N/f,z.N/f)
 def folder(m,i=0):return root/'models'/f'{m}_{i}'
 def cp(m,i=0):return folder(m,i)/'checkpoints/model_5.pth'
 def finish(m,i=0):
  f=cp(m,i);f.parent.mkdir(parents=True,exist_ok=True);f.write_text(f'{m}_{i}')
  (folder(m,i)/'hydra.yaml').write_text(f'{m}:{i}')
  dump(folder(m,i)/'complete.json',dict(model=m,training_seed=i,state='complete',checkpoints={'5':dict(optimizer_steps=309645,sha256=digest(f))}))
 for m in ['C0','S0','S6','P50']:finish(m)
 finish('C6',1)
 n.cp=cp;n.folder=folder;n.free=n.released=lambda:True;n.morning=lambda m:None
 n.ev=types.SimpleNamespace(checkpoint=lambda m,i:digest(cp(m,i)),colors=n.ev.colors,proto=n.ev.proto)
 n.refresh=lambda *args:None
 os.chdir(z.N);n.Q={'jobs':[]};n.plan()
 for j in n.Q['jobs']:
  if j['model'] in ['P50','S6'] and (j['kind']=='train' or j['model']=='S6'):j.update(state='complete')
 dump(n.M,n.Q);dump(r.M,load(old/'review.json'))
 trace=[]
 def run(j,fds):
  t='night' if 'key' in j else 'review'
  assert z.reserved(fds[:4])
  assert Path.cwd()==(z.N if t=='night' else z.Y)
  assert load(n.M)['pid']==load(r.M)['pid']==os.getpid()
  assert len([q for p in (n.M,r.M) for q in load(p)['jobs'] if q['state']=='running'])==1
  key=z.label(t,j)
  assert key not in trace,key
  trace.append(key)
  if j['kind']=='train':finish(j['model'])
  if key=='C7-SG_fit_0':
   finish('S6',1);finish('C0',1)
  if key=='S7-SG_fit_0':
   for m in ['C0','C6','S6']:finish(m,2)
  if j['kind']=='fit':
   cmd=z.resolve(j['model'],load(Y/'fit_specs.json')[j['model']]['command'])
   assert Path(cmd[1]).exists()
  if j['kind'] in ['default','redBlock'] and t=='night':
   assert j['checkpoint']==digest(cp(j['model'],j['seed']))
  return {}
 n.execute=r.execute=run
 z.main()
 print('dispatch',trace)
 assert all(q['state'] in ('complete','verified','reused') for p in (n.M,r.M) for q in load(p)['jobs'])
 assert all(trace.count(dep['key'])==1 for dep in z.policy['dependencies'])
 assert [s for s in trace if s.endswith(('_fit_0','_train'))]==['C7-SG_fit_0','C7-ref_fit_0','S7-SG_fit_0','S7-ref_fit_0','P23_fit_0','Cycle_fit_0','P25_0_train','P75_0_train','S5_0_train','S4_0_train']
 count=len(trace);z.main();assert len(trace)==count
 print('PASS',count,'dispatches, restart with zero duplicates')
