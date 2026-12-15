from pathlib import Path
import sys,os
Y=Path(__file__).resolve().parent
N=Y.parent/'overnight_2026-12-15'
sys.path.insert(0,str(N))
from common15 import *
sys.path.insert(0,str(L))
V=W/'mechanisms15';V.mkdir(exist_ok=True)
os.chdir(Y)
def rank(x):
 x=x.reshape(-1,x.shape[-1]).astype(float);x-=x.mean(0);s=np.linalg.eigvalsh(x.T@x if len(x)>x.shape[1] else x@x.T)
 s=s[s>1e-12];s/=s.sum();return np.exp(-np.sum(s*np.log(s)))
