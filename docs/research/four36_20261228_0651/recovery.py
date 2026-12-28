from run36 import *
# An operator must diagnose an infrastructure interruption first.
def recover(id0,diagnosis):
 assert diagnosis in ('host-reboot','worker-lost','infrastructure-oom','filesystem-interruption')
 a,=[a for a in matrix if name(*a)==id0]
 d=root(*a)
 with (O/'brightness.lock').open('a') as l,(O/'owner.lock').open('a') as owner:
  for f in (l,owner):fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert not (O/'four36_trace_difference.json').exists()
  assert (d/'started').exists() and not any((d/f).exists() for f in ['done.json','verified.json','per_iter_logs.json','tasks.csv'])
  if (d/'active.json').exists():assert not Path('/proc',str(read(d/'active.json')['pid'])).exists()
  frozen();j,=[j for j in read(queue) if j['id']==id0]
  for f,h in j['pins'].items():assert sha(f)==h
  assert sha(cp(*a[:2]))==refs[a[0],a[1],'redBlock']['checkpoint']
  dest=O/'four36_attempts'/id0/stamp()
  dest.parent.mkdir(exist_ok=True,parents=True)
  d.rename(dest);save(dest/'diagnosis.json',dict(reason=diagnosis,key=read(manifest)['matrix'][matrix.index(a)]['key']))
  print('retained',dest)
if __name__=='__main__':recover(*sys.argv[1:])
