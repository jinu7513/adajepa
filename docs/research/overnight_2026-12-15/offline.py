"""Verify the exported results using only Python and NumPy. Does not start jobs."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
root=Path(__file__).resolve().parent
def records(n):
    with (root/n).open() as f:
        return list(csv.DictReader(f))
tasks=records('tasks.csv')
ep=[int(t['episode']) for t in tasks]
assert len(set(ep))==48 and len(tasks)==50
g=defaultdict(list)
for r in records('outcomes.csv'):
    k=r['model'],r['seed'],r['color']
    assert int(r['task'])==len(g[k]) and int(r['episode'])==ep[len(g[k])]
    g[k].append(100*int(r['success']))
for v in g.values():
    assert len(v)==50
for m in ('D0','S0','C0','D7','S7','C7'):
    print(m,'Default / Red, seed 0',*[np.mean(g[m,'0',c]) for c in ('default','redBlock')])
u,v=np.unique(ep,return_inverse=True)
w=np.random.default_rng(1215).multinomial(len(u),np.ones(len(u))/len(u),10000)[:,v]
for a,b in ('SD','CD','CS'):
    def diff(m):
        return np.subtract(g[m+'7','0','redBlock'],g[m+'0','0','redBlock'])
    x=diff(a)-diff(b)
    print(a,b,'Red 0→7',x.mean(),np.quantile((w@x)/w.sum(1),[.025,.975]))
c=defaultdict(list)
for r in records('clusters.csv'):
    c[r['model'],r['seed'],r['mode'],r['bank']].append(r)
for r in records('mechanism.csv'):
    data=c[r['model'],r['seed'],r['mode'],r['bank']]
    assert len(data)==15
    def mean(k):
        return np.mean([float(x[k]) for x in data])
    for key,n,d in [('A','actual','radius2'),('P','predicted','radius2'),('E','error','radius2'),('NSE','error','actual'),('RQ','Rprediction','Rtransition'),('RNSE','Rloss','Renergy')]:
        np.testing.assert_allclose(float(r[key]),mean(n)/max(mean(d),1e-20))
cost=defaultdict(dict)
for r in records('physical_costs.csv'):
    cost[r['start']][r['id']]=float(r['xy2'])/400+(float(r['rad'])/(np.pi/9))**2
for r in records('physical.csv'):
    k=cost[r['start']]
    v=np.mean([k[i] for i in r['chosen'].split()])-min(k.values())
    np.testing.assert_allclose(v,float(r['block']),atol=1e-10)
print('Validated',len(g),'deployment cells,',len(c),'mechanism rows and all physical scores')
