from common27 import *
from collections import defaultdict
samples=defaultdict(list);out=[]
for r in rows(M/'probes.csv'):samples[r['model'],r['seed'],r['color'],r['source']].append(r)
for (m,i,c,label),rs in samples.items():
 assert len(rs)==15
 w=np.vstack([np.ones(15)/15,weights([r['episode'] for r in rs])])
 for k in ['sse','angle_sse']:
  a=np.sqrt((w@[float(r[k]) for r in rs])/(w@[float(r['n']) for r in rs]))
  out.append(dict(model=m,seed=i,color=c,source=label,metric='center_pixels' if k=='sse' else 'orientation_rad',rmse=a[0],lo=ci(a[1:])[0],hi=ci(a[1:])[1]))
write(M/'probe_stats.csv',out)
