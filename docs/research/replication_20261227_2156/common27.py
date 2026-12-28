from pathlib import Path
import sys
M=Path(__file__).resolve().parent
X=M.parent/'paper_b_v5_20261218_2352'
sys.path.insert(0,str(X))
from env5 import *
O=W/'rep27'
sys.path[:0]=[str(D),str(F),str(Y)]
def path(m,i=0):
 if m in ['Cycle','P23']:return V/'fits'/m
 if m.endswith('-SG') and i==1:return H/'fits'/f'{m}_1'
 if m.endswith('-late') or (m in ['S4','S5'] and i):return O/'fits'/f'{m}_{i}'
 return directory(m,i)
def stamp():
 import datetime
 return datetime.datetime.now().astimezone().isoformat()
def lockplan():
 check()
 assert sha(M/'PLAN.md')==read(M/'freeze.json')['plan']
