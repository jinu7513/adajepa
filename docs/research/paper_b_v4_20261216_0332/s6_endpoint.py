"""Complete the previously unavailable S6 three-frame point without changing v4 discovery tables."""
from base4 import *
exec((F/'curves4.py').read_text().split('a=[measure_file')[0])
r=measure_file('S6',folder('S6')/'checkpoints/model_5.pth',309645)
assert {a['checkpoint'] for a in rows(N/'cells.csv') if a['model']=='S6' and a['seed']=='0'}=={r['checkpoint']}
tab('s6_endpoint.csv',[dict(seed=0,**r)],'H6','retrospective')
print(r)
# Match episode IDs before bootstrap. Preserve energy denominators within each model.
out=[]
for bank_name in ['H1','temporal']:
 vals={}
 for m in ['S6','S7','C6','C7','D6','D7']:
  rr=sorted([x for x in rows(N/'clusters.csv') if x['model']==m and x['seed']=='0' and x['mode']=='joint' and x['bank']==bank_name],key=lambda x:int(x['episode']))
  ids=[int(x['episode']) for x in rr]
  if not vals:ref=ids
  assert ids==ref and len(set(ids))==15
  w=paired(ids)
  mean=lambda k:w@np.array([float(x[k]) for x in rr])
  vals[m]=dict(A=mean('actual')/mean('radius2'),tracking=mean('error')/mean('actual'),response=mean('Rloss')/mean('Renergy'))
 for m in ['S','C','D']:
  for key,v in vals[m+'7'].items():
   b=vals[m+'6'][key]
   out.append(dict(seed=0,bank=bank_name,regime=m,metric=key,direct=b[0],residual=v[0],**summary(v-b)))
tab('s6_paired.csv',out,'H4/B1','retrospective')
