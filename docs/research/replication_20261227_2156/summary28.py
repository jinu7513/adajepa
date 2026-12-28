"""Audit anchor counts, preserve the failed attempts and update the eligibility ledger."""
from gate27 import *
verify();out=[]
first=rows(M/'attempt1_residuals.csv')
last=rows(M/'block2_residuals.csv')+rows(M/'extra_D7_0_residuals.csv')
def select(data,m,i,stage):
 a=[r for r in data if (r['model'],r['seed'],r['stage'])==(m,str(i),stage)]
 if a:assert sorted((int(v['start']),int(v['color'])) for v in a)==list(itertools.product(range(15),range(2)))
 return a
def worst(a):return max([max(float(v[k]) for k in ['endpoint','prediction','goal']) for v in a],default='')
for m,i in required+extra:
 hist=select(last,m,i,'historical');old=select(first,m,i,'current');new=select(last,m,i,'current')
 assert len(new)==30 and all(v['passed']=='True' for v in new)
 if m in ['C4','C5'] and not i:backend='CPU32 replay'
 elif (O/f'panel_{m}_{i}_0.npz').exists():backend='CUDA32 replay'
 else:backend='unchanged V5 CPU8'
 out.append(dict(model=m,seed=i,backend=backend,anchors=len(new),v5_failed_max=worst(hist),attempt1_max=worst(old),final_max=worst(new),failed_anchors=sum(v['passed']!='True' for v in new)))
write(M/'reference_summary.csv',out)
a=rows(M/'manifest.csv')
for t in a:
 if t['bank']=='V5x15x32' and (t['model'],int(t['seed'])) in required+extra:
  assert (O/("metric_%s_%s.csv"%(t['model'],t['seed']))).exists()
  t['status']='verified'
write(M/'manifest.csv',a)
