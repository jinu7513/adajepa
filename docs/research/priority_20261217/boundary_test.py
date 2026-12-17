"""Use isolated temporary files and own sleeper subprocesses only."""
import handover17 as h
import tempfile,sys,subprocess,os,time
from pathlib import Path
with tempfile.TemporaryDirectory() as td:
 root=Path(td)
 h.A17=h.B=h.Z=h.V=h.N=h.D17=root
 h.manifest=root/'joint.json'
 h.dump(h.manifest,[])
 h.dump(root/'pins.json',{})
 h.launch=lambda g:None
 for g in [1,2,0]:
  refs={};procs=[]
  for k in (['0','review'] if not g else [str(g)]):
   p=subprocess.Popen([sys.executable,'-c','import time;print(1,flush=True);time.sleep(60)'],cwd=td,stdout=subprocess.PIPE)
   assert p.stdout.readline()==b'1\n'
   refs[k]=h.identity(p.pid);procs.append(p)
   path={'review':'review.json','0':'manifest.json'}.get(k,f'gpu{k}_status.json')
   state={'review':'waiting_overnight','0':'waiting_gpu'}.get(k,'waiting_for_shared_evaluation_lease')
   h.dump(root/path,dict(pid=p.pid,gpu=k,state=state,jobs=[]))
  h.dump(root/'owners.json',refs)
  h.handover(g)
  assert h.load(root/f'handoff{g}.json')['stage']=='transferred'
  assert all(p.wait(timeout=5)==-15 for p in procs)
  print(g,'mock boundary passed')
