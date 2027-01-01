import sys
from pathlib import Path
jdir=Path(__file__).resolve().parent
sys.path.insert(0,str(jdir.parent/'priority_20261231_0729'))
from base31 import *
temp=W/'boundary01'
modes={'rim12':12,'rim8':8,'jump':4,'ramp':4}
cells=[(m,i,s) for i in range(3) for s in ['rim12','jump','rim8','ramp'] for m in ['S7','C7']]
def folder(m,i,s):return temp/f'{m}_{i}_{s}'
def imagehash(x):return hashlib.sha256(x.tobytes()).hexdigest()
def visual(data):return [imagehash(data[f]['visual'][i,0]) for i in range(50) for f in ['obs_0','obs_g']]
def sample(m,i,s):
 return pickle.load(open(root(m,i,modes[s])/'plan_targets.pkl','rb'))
