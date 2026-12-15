import os,sys,csv,json,hashlib,time,subprocess,itertools,math,statistics,shutil
from pathlib import Path
import numpy as np
N=Path(__file__).resolve().parent
R=N.parent
H=Path.home()
L=H/'adajepa-two-track'
B=L/'two_track_outputs/seed0_a5500/factorial16'
T=B/'joint_training_seeds_20261214'
W=H/'adajepa-visual-robustness'
J=W/'joint_deployment_20261214'
Z=W/'overnight15'
Z.mkdir(exist_ok=True)
A=R/'action_offset_2026-12-14'
O=R/'objective_appearance_dynamics_2026-12-14'
sys.path[:0]=list(map(str,[J,T,A,O,L]))
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else digest(f)
def digest(f):
 h=hashlib.sha256()
 for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def ident(x):return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()
def put(p,t):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp'+str(os.getpid()));q.write_text(t);q.replace(p)
def save(p,x):put(p,json.dumps(x,indent=2,default=str,allow_nan=False))
def rows(p):
 with open(p) as f:return list(csv.DictReader(f))
def write(p,rs):
 import io
 f=io.StringIO();rs=list(rs);w=csv.DictWriter(f,list(dict.fromkeys(k for r in rs for k in r)),lineterminator='\n');w.writeheader();w.writerows(rs);put(p,f.getvalue())
def folder(m,i=0):
 if i:return B/('joint_training_seeds_20261205' if m in ['D0','D7','C7','S7'] else T.name)/f'seed{i}'/m
 return B/'same_window_controls'/m if m in ('S0','S7') else Z/'fits'/m if m[0] in 'SP' else B/m
def cp(m,i=0):return folder(m,i)/'checkpoints/model_5.pth'
def weights(ids):
 u,v=np.unique(ids,return_inverse=True);w=np.random.default_rng(1215).multinomial(len(u),np.ones(len(u))/len(u),10000)[:,v];return w/w.sum(1,keepdims=True)
def ci(a):return np.quantile(a,[.025,.975])
def sq(x):return (x*x).sum(-1)
def ctr(x):return x-x.mean(-2,keepdims=True)
