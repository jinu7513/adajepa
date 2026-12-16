"""Retain published checkpoints through atomic replacement. No writes to the trainer tree."""
from base4 import *
import fcntl,tempfile
names=['C7-SG','S7-SG','C7-ref','S7-ref']
def copy_file(src,dst):
 dst.parent.mkdir(exist_ok=True,parents=True)
 with src.open('rb') as src_fd:
  stat=os.fstat(src_fd.fileno())
  assert shutil.disk_usage(K).free>30*1024**3+stat.st_size
  tmp=dst.with_suffix('.part')
  with tmp.open('wb') as out:shutil.copyfileobj(src_fd,out,1024**2)
  assert tmp.stat().st_size==stat.st_size
  tmp.replace(dst)
  save(dst.with_suffix('.json'),dict(source=src.name,time=time.time(),size=stat.st_size,hash=sha(dst)))
def main():
 lock=open(K/'retain.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 seen=set()
 while True:
  early=False;done=0
  for name in names:
   folder=V/'fits'/name;ck=folder/'checkpoints';dst=K/'retained'/name
   ref=name.endswith('ref')
   if not folder.exists():continue
   if ref:
    p=ck/'model_latest.pth'
    if not (folder/'diag/000300.json').exists():early=True
    if p.exists():
     s=p.stat().st_mtime_ns
     if s not in seen:
      target=dst/f'{s}.pth'
      if not target.with_suffix('.json').exists():copy_file(p,target)
      seen.add(s);print(name,s,flush=True)
     if (folder/'diag/000300.json').exists() and time.time()-p.stat().st_mtime>120:done+=1
   else:
    for e in [1,3,5]:
     p=ck/f'model_{e}.pth';target=dst/p.name
     if p.exists() and not target.with_suffix('.json').exists():copy_file(p,target)
    done+=int((dst/'model_5.json').exists())
  if done==4:return
  time.sleep(.2 if early else 3)
if __name__=='__main__':
 if '--test' in sys.argv:
  with tempfile.TemporaryDirectory(dir=K) as d:
   p=Path(d)/'model.pth';q=Path(d)/'out.pth';p.write_bytes(b'unit');copy_file(p,q);p.write_bytes(b'next');assert q.read_bytes()==b'unit' and sha(q)==read(q.with_suffix('.json'))['hash']
 else:main()
