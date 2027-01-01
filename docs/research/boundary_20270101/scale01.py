from core01 import *
q=np.vstack([np.ones(15)/15,weights(range(15))])
tab=[];data={}
source=rows(jdir.parent/'attenuation_20261228_0707/metrics_by_seed.csv')
for f in sorted(temp.glob('h1_*.csv')):
 for k in ('12','8'):
  a=[x for x in rows(f) if x['color']==k];m,i=a[0]['model'],a[0]['seed']
  v={key:q@np.array([float(x[key]) for x in a]) for key in ['R','P','D','G','L','rimR','rimP','rimL']}
  old=next(r for r in source if (r['model'],r['seed'],r['color'])==(m,i,k))
  for key,value in [('rho',v['R']/v['D']),('rho_hat',v['P']/v['G']),('response',v['L']/v['R'])]:
   assert np.isclose(float(old[key]),value[0],rtol=1e-6)
  for prefix in ('','rim'):
   r,p,l=[v[prefix+y] for y in 'RPL']
   for metric,value in [('L/D',l/v['D']),('predicted/actual RMS',np.sqrt(p/r)),('cosine',(p+r-l)/(2*np.sqrt(p*r)))]:
    data[m,i,k,metric,prefix]=value
for (m,i,k,metric,prefix),value in list(data.items()):
 if i=='1':data[m,'replication',k,metric,prefix]=(value+data[m,'2',k,metric,prefix])/2
for (m,i,k,metric,prefix),value in data.items():
 if prefix:continue
 b=data[m,i,k,metric,'rim'];lo,hi=ci((b-value)[1:])
 tab.append(dict(model=m,seed=i,color=k,metric=metric,baseline=value[0],black=b[0],change=b[0]-value[0],lo=lo,hi=hi))
write(jdir/'scale.csv',tab)
