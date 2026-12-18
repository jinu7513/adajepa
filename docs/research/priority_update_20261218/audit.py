"""Read-only interim analysis for the Dec 17 amendment."""
import csv
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
base = root/'overnight_2026-12-15'

def rows(name):
    with (base/name).open() as f:
        return list(csv.DictReader(f))

def weights(ids):
    u, v = np.unique(ids, return_inverse=True)
    w = np.random.default_rng(1215).multinomial(len(u), np.ones(len(u))/len(u), 10000)[:,v]
    return np.vstack([np.ones(len(ids))/len(ids), w/w.sum(1,keepdims=True)])

def report(name, x):
    print(name, *(round(i, 5) for i in (x[0], *np.percentile(x[1:], [2.5,97.5]))))

out = rows('outcomes.csv')
clusters = rows('clusters.csv')
for seed in '01':
    print('seed',seed)
    match = None
    values = {}
    for model in 'C7 C6 S7 S6 C0 D7 D0'.split():
        for color in ('redBlock','default'):
            data = sorted((r for r in out if (r['model'],r['seed'],r['color'])==(model,seed,color)),key=lambda r:int(r['task']))
            ids = [[int(r[k]) for k in ('task','segment_index','episode','offset','rollout_and_planner_seed')] for r in data]
            if match is None:
                match = ids
                assert len(set(i[2] for i in ids))==48
                w = weights([i[2] for i in ids])
            assert ids==match and len(set(i[0] for i in ids))==50
            values[model,color] = 100*(w @ [float(r['success']) for r in data])
    for label, models in [('CS',['C7','C6','S7','S6']),('CD',['C7','C0','D7','D0'])]:
        red, default = [sum(sign*values[m,c] for sign,m in zip((1,-1,-1,1),models)) for c in ('redBlock','default')]
        report(label+' Red', red)
        report(label+' Default', default)
        report(label+' specificity',red-default)
    for bank in ('temporal','H1'):
        metrics = []
        for m in ('S6','S7'):
            data = sorted((r for r in clusters if (r['model'],r['seed'],r['bank'],r['mode'])==(m,seed,bank,'joint')),key=lambda r:int(r['cluster']))
            ids = [(int(r['cluster']),int(r['episode'])) for r in data]
            if m=='S6':
                match = ids
                w = weights([i[1] for i in ids])
            assert ids==match and len(set(ids))==15
            actual, error, energy, radius2 = [w @ [float(r[k]) for r in data] for k in ('actual','error','Denergy','radius2')]
            metrics.append(np.array([error/actual,error/radius2,actual/radius2,actual/energy]))
        for k,a,b in zip(('NSE','E','A','relative'),*metrics):
            report(f'{bank} {k} {a[0]:.5f} to {b[0]:.5f}',b-a)
