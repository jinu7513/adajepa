from pathlib import Path
import sys,os
U=Path(__file__).resolve().parent
sys.path.insert(0,str(U.parent/'mechanisms_2026-12-15'))
from local15 import *
D=W/'residual_dr_v3_0301'
os.chdir(U)
assert sha('PLAN.md')==(D/'plan.sha').read_text().split()[0]
def prior():
 import torch
 g=dict(D=D)
 exec((Y/'gradient.py').read_text().split('probe=torch.stack')[0].replace("V/'gradient.lock'","D/('gradient'+str(os.getpid())+'.lock')").replace("f=V/f'batch{t}.pt'","f=(V if t<11 else D)/f'batch{t}.pt'") ,g);os.chdir(U)
 exec('def make('+ (Y/'gradient.py').read_text().split('def make(')[1].split('def step')[0] ,g);os.chdir(U)
 return g
