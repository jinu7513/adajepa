"""Retire only childless idle legacy dispatchers under exclusive admission, after the running jobs return."""
from paths17 import *
import signal,select
def identity(pid):
 p=Path('/proc')/str(pid)
 return dict(pid=pid,start=(p/'stat').read_text().split(') ')[1].split()[19],cmd=(p/'cmdline').read_bytes().decode().split('\0')[:-1],cwd=str((p/'cwd').resolve()),owner=p.stat().st_uid)
def idle(pid):
 return all(not k.read_text().strip() for k in Path(f'/proc/{pid}/task').glob('*/children'))
def record():
 refs={}
 for k,p in [('0',N/'manifest.json'),('review',V/'review.json'),('1',D17/'gpu1_status.json'),('2',D17/'gpu2_status.json')]:
  st=load(p);r=identity(st['pid'])
  assert r['owner']==os.getuid() and Path(r['cmd'][2]).name=={'0':'worker15.py','review':'queue_follow.py'}.get(k,'worker.py')
  assert r['cwd']==str({'0':N,'review':Y}.get(k,D17))
  if k in ('1','2'):assert r['cmd'][-2:]==['--gpu',k]
  refs[k]=r
 assert not (A17/'owners.json').exists()
 dump(A17/'owners.json',refs)
def retire(k,st_path,expected):
 r=load(A17/'owners.json')[k];pid=r['pid']
 if not Path(f'/proc/{pid}').exists():return
 fd=os.pidfd_open(pid)
 try:
  for i in range(600):
   assert identity(pid)==r and r['owner']==os.getuid()
   s=load(st_path)
   if s['state']==expected and idle(pid):
    if k in ['review','0']:
     assert s['pid']==pid and not any(j['state']=='running' for j in s['jobs'])
    else:
     assert str(s['gpu'])==k
     assert not any(status(j).get('state')=='running' and str(status(j).get('gpu'))==k for j in load(manifest))
    assert idle(pid)
    print('Idle dispatcher handover',pid,expected,time.ctime(),flush=True)
    signal.pidfd_send_signal(fd,signal.SIGTERM)
    assert select.select([fd],[],[],25)[0]
    return
   time.sleep(2)
  raise RuntimeError('No safe boundary observed, scheduler untouched')
 finally:os.close(fd)
def handover(g):
 state=A17/f'handoff{g}.json'
 def mark(stage):dump(state,dict(stage=stage,pid=os.getpid(),time=time.time(),gpu=g))
 with contextlib.ExitStack() as guard:
  lock17(guard,A17/f'gate{g}.lock')
  mark('armed')
  with contextlib.ExitStack() as adm:
   lock17(adm,B/f'.shared-eval-gpu{g}.lock',True)
   mark('boundary')
   for p,h in load(A17/'pins.json').items():assert digest(p)==h,p
   if g:
    retire(str(g),D17/f'gpu{g}_status.json','waiting_for_shared_evaluation_lease')
    lock17(adm,D17/f'.worker{g}.lock')
   else:
    retire('0',N/'manifest.json','waiting_gpu')
    lock17(adm,Z/'.worker.lock')
    retire('review',V/'review.json','waiting_overnight')
    lock17(adm,V/'.reviewer.lock')
   assert load(manifest)==load(A17/'joint.json')
   mark('transferred')
 launch(g)
def launch(g):
 # Both native singleton and per-device locks are acquired by the replacement.
 cmd=['joint17.py',str(g)] if g else ['zero17.py','--run']
 os.execv(P,[P,'-u',str(G/cmd[0]),*cmd[1:]])
if __name__=='__main__':
 if sys.argv[1]=='--record':record()
 else:
  g=int(sys.argv[1]);assert g in (0,1,2)
  state=A17/f'handoff{g}.json'
  if state.exists() and load(state)['stage']=='transferred':launch(g)
  else:handover(g)
