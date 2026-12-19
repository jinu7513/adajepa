from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'overnight_2026-12-15'))
from common15 import *
E=W/'sg18'
V=W/'mechanisms15'
K=W/'paper_b_v4_0332'
Y=R/'mechanisms_2026-12-15'
F=R/'paper_b_v4_20261216_0332'
models=['C7','S7','C7-SG','S7-SG']
def run(m,i=0):
 assert i==0 and m in models
 return V/'fits'/m if m.endswith('-SG') else folder(m)
def ck(m,i=0):return run(m,i)/'checkpoints/model_5.pth'
def ready(m):
 if '-' not in m:return True
 job=read(run(m)/'review_job.json')
 assert job['spec']['training_seed']==0 and job['spec']['block_visual_skip'] and job['spec']['max_steps']==309645
 return any(j['id']==job['id'] and j['state']=='verified' for j in read(V/'review.json')['jobs'])
