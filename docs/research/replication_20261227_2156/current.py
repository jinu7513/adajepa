from common27 import *
import protocol as p
cells=rows(M/'manifest.csv');tasks=rows(M/'tasks.csv')
for j in read(O/'queue.json'):
 m,i,c=j['model'],str(j['seed']),j['kind']
 if c not in p.colors:continue
 root=O/'jobs'/j['id']
 t=next(v for v in cells if (v['model'],v['seed'],v['color'])==(m,i,c))
 if (root/'done.json').exists():
  r=rows(root/'tasks.csv');assert len(r)==50 and all(x['checkpoint']==t['checkpoint'] for x in r)
  assert all(all(x[k]==str(y[k]) for k in y) for x,y in zip(r,p.ev.tasks))
  t.update(status='complete',count=sum(int(x['success']) for x in r))
  tasks=[x for x in tasks if (x['model'],x['seed'],x['color'])!=(m,i,c)]+r
 elif (root/'failed.json').exists():t.update(status='failed')
 elif (root/'active.json').exists():t.update(status='started')
 else:t.update(status='reserved')
write(M/'manifest.csv',cells);write(M/'tasks.csv',tasks)
