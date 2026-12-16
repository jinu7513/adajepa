from pathlib import Path
import os,sys
F=Path(__file__).resolve().parent
sys.path.insert(0,str(F.parent/'residual_dr_v3_2026-12-16_0301'))
from v3 import *
os.chdir(F)
K=W/'paper_b_v4_0332'
assert sha(F/'PLAN_V4.md')==(K/'plan.sha').read_text().split()[0]
bank=B/'transition_geometry_followup/20261201_v2/full_h1/bank'
def tab(p,a,claim,scope='retrospective'):
 write(F/p,[dict(claim=claim,scope=scope,**r) for r in a])
def cached(p,fn):
 if not p.exists():save(p,fn())
 return read(p)
def npz(p,**kw):
 q=p.with_suffix('.tmp.npz');np.savez(q,**kw);q.replace(p)
def paired(ids):
 return np.vstack([np.ones(len(ids))/len(ids),weights(ids)])
def summary(x):
 return dict(value=x[0],lo=ci(x[1:])[0],hi=ci(x[1:])[1])
