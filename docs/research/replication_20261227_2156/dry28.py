"""Prespecified seed-0 dry run. Colorwise comparisons and Red minus panel are exploratory."""
from gate27 import *
assert read(gatefile)['passed']
out=[]
for x in 'SC':
 for k in ['A','E','sumA','sumE']:
  blocks=[]
  for j in range(4,8):
   r=rows(O/f'metric_{x}{j}_0.csv');a=[]
   for c in colors[5:]+['Red']:
    vals=[v for v in r if v['color']==c];assert [int(v['start']) for v in vals]==list(range(15))
    a.append([float(v[k])/(32 if k.startswith('sum') else 1) for v in vals])
   blocks.append(np.asarray(a))
  u,v=blocks[1]-blocks[0],blocks[3]-blocks[2]
  for name,z in [('45',u),('67',v),('J',v-u)]:
   mean=z[:16].mean(0)
   for c,a in zip(colors[5:]+['Red','panel','Red_minus_panel'],[*z,mean,z[-1]-mean]):
    out.append(dict(family=x,seed=0,metric=k.replace('sum','raw'),contrast=name,color=c,**d.summary(a)))
write(M/'dry_run_by_color.csv',out)
