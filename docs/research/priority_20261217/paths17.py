import os,sys,json,time,hashlib,fcntl,subprocess,contextlib
from pathlib import Path
G=Path(__file__).resolve().parent
R=G.parent
N=R/'overnight_2026-12-15'
Y=R/'mechanisms_2026-12-15'
F=R/'paper_b_v4_20261216_0332'
W=Path.home()/'adajepa-visual-robustness'
A17=W/'priority17'
D17=W/'joint_queue_20261214'
Z=W/'overnight15'
V=W/'mechanisms15'
L=Path.home()/'adajepa-two-track'
B=L/'two_track_outputs/seed0_a5500/factorial16'
T=B/'joint_training_seeds_20261214'
P=sys.executable
manifest=D17/'pusht_joint_training_seeds_jobs.json'
old=A17/'backup'
def load(p):return json.loads(Path(p).read_text())
def dump(p,v):
 tmp=p.with_name(p.name+'.tmp'+str(os.getpid()));tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def digest(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def lock17(stack,p,wait=False):
 f=stack.enter_context(p.open('a'))
 fcntl.flock(f,fcntl.LOCK_EX|(0 if wait else fcntl.LOCK_NB))
 return f.fileno()
def status(j):
 p=D17/'jobs'/j['id']/'status.json'
 return load(p) if p.exists() else {}
def jid(m,i):return f'pusht_joint_seed{i}_{m}'
def rank17(jobs,gpu):
 # Take the assigned lane first. Steal from the other lane only after local priorities drain.
 def key(j):
  lane=j.get('lane')
  return (0 if lane==gpu else 1 if lane else 2,j['priority'],j['id'])
 return sorted(jobs,key=key)
