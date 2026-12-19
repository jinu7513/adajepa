from pathlib import Path
import sys
X=Path(__file__).resolve().parent
R=X.parent
N=R/'overnight_2026-12-15'
sys.path.insert(0,str(N))
from common15 import *
H=W/'v5_2352'
F=R/'paper_b_v4_20261216_0332'
U=R/'residual_dr_v3_2026-12-16_0301'
Y=R/'mechanisms_2026-12-15'
G=R/'priority_20261217'
D=R/'sg_deployment_20261218'
V=W/'mechanisms15'
E=W/'sg18'
K=W/'paper_b_v4_0332'
bank=B/'transition_geometry_followup/20261201_v2/full_h1/bank'
def check():
 for f,h in read(X/'freeze.json').items():assert sha(X/f)==h,f
def directory(m,i):return V/'fits'/m if '-' in m else folder(m,i)
def pack(p,**kw):
 t=p.with_suffix('.tmp.npz');np.savez(t,**kw);t.replace(p)
