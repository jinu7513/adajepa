from cache4 import *
from datetime import datetime
def stamp(t):return datetime.fromtimestamp(t).astimezone().isoformat()
paths=[];adam=[]
for p in sorted(K.glob('path_*.json')):
 a=read(p);adam.extend(a.pop('branches'));paths.append(a)
assert len(paths)>=7 and all(r['check'] for r in paths) and len({r['window'] for r in paths})==1
tab('gradient_paths.csv',paths,'H2');tab('adam_branches.csv',adam,'H2')
cells=[];means={}
for col in ['default','redBlock']:
 for m in ['C0','C7','D0','D7']:
  mean=[]
  for seed in range(3):
   key=dict(model=m,seed=seed,color=col)
   q=next((r for r in rows(U/'deployment_summary.csv') if r['model']==m and r['training_seed']==str(seed) and r['color']==col),None)
   if q:
    s=int(q['success']);assert q['epoch']=='5' and q['n']=='50' and q['evaluation_seed']=='100'
    key.update(gate=q['gate'],percent=s*2,logit=math.log((s+.5)/(50.5-s)),checkpoint=q['checkpoint'])
    if seed:mean.append(s*2)
   else:key.update(reason='Absent from v3 snapshot. See existing replication monitor.')
   cells.append(dict(claim='H5',scope='independent training replication' if seed else 'previously observed',**key))
  if len(mean)==2:means[m,col]=np.mean(mean)
assert [means[k,'redBlock'] for k in ('C7','D7','D0')]==[76,10,5]
write('replication_cells.csv',cells)
a=[]
for r in rows(U/'interactions.csv'):
 if r['regimes']=='CD' and r['pair']=='07' and r['color'] in ('default','redBlock','specificity') and r['scope']!='all':
  cohort=r.pop('scope')
  a.append(dict(claim='H5',scope='previously observed' if cohort=='discovery' else 'independent training replication',cohort=cohort,**r))
write('replication.csv',a)
tab('gate_audit.csv',rows(U/'factorial.csv'),'H3','previously observed')
x=np.load(K/'scenes0.npz')['h'][0];pixels=[]
for i,j in [(0,3),(3,0),(0,2),(2,0),(6,0),(1,0)]:
 z=x[i][(x[i]!=x[j]).any(2)]
 v,n=np.unique(z,axis=0,return_counts=True)
 pixels.append(dict(condition=i,reference=j,changed=len(z),modes=[(v[k].tolist(),int(n[k])) for k in n.argsort()[::-1][:4]]))
save('paint_modes.json',dict(claim='H4/B2',frame='start 0 history 0',comparisons=pixels))
for pattern in ['[DSC]7_*.json','H5_*.json','path_*.json']:
 t=[read(p) for p in K.glob(pattern)]
 print(pattern,len(t),sum(r['seconds'] for r in t),max(r['peak_kib'] for r in t))
print('means',means)
