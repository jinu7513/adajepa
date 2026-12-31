import sys
from pathlib import Path
here=Path(__file__).resolve().parent
A36=here.parent/'four36_20261228_0651'
sys.path.insert(0,str(A36))
from study import *
sys.path.insert(0,str(A36))
from run36 import record
import fcntl,contextlib,traceback
work=W/'priority31';work.mkdir(exist_ok=True)
def uuid(g):
 return subprocess.check_output(['nvidia-smi','-i',str(g),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
@contextlib.contextmanager
def lease(g):
 assert g in (1,2)
 with contextlib.ExitStack() as stack:
  fds=[]
  for k in ['shared-eval','worker']:
   f=stack.enter_context((B/f'.{k}-gpu{g}.lock').open('a'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);fds.append(f.fileno())
  uid=uuid(g)
  if subprocess.check_output(['nvidia-smi','-i',uid,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():raise BlockingIOError()
  assert read(W/f'joint_queue_20261214/gpu{g}_status.json')['state']=='complete'
  yield dict(cwd=L,env=dict(p.n.env,CUDA_VISIBLE_DEVICES=uid,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',SDL_VIDEODRIVER='dummy'),pass_fds=tuple(fds))
def guard():
 d=O/'jobs/S7-late_0_fit'
 return not any((d/f).exists() for f in ['done.json','failed.json']) and Path('/proc',str(read(d/'active.json')['pid'])).exists()
