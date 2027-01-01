from pathlib import Path
import sys
I=Path(__file__).resolve().parent
sys.path.insert(0,str(I.parent/'four36_20261228_0651'))
from study import *
from run36 import record
import gate
store=W/'inverse0101'
models0=[g+str(n) for g in 'CSD' for n in range(4,8)]
cases0=[(m,i) for m in models0 for i in range(3)]
def ck(m,i):return path(m,i)/'checkpoints/model_5.pth'
def dest(m,i,c):
 r=refs.get((m,i,c))
 return Path(r['source']) if r else O/f'jobs/{m}_{i}_{c}'
refs.update({(r['model'],int(r['seed']),r['color']):r for r in rows(N/'cells.csv') if r['model'] in models0 and r['color'] in p.colors})
replay=B/'C7/contact_diagnostics/replays'
def selection(m,i):
 d=path(m,i)/'selection.json'
 return d if d.exists() else O/'eligibility'/m/'selection.json' if i==0 else d
