from common import *
def join(tag):
 return [t for m,i in fits for t in rows(cache/f'{tag}_{m}_{i}.csv')]
def main():
 locked();write(out/'probes.csv',join('probe'));write(out/'probe_settings.csv',join('settings'))
 energy=join('energy');write(out/'contact_starts.csv',energy)
 def pooled(df,idx,fields,calc):
  d=collections.defaultdict(lambda:np.zeros((15,len(fields))))
  for r in df:d[tuple(r[t] for t in idx)][int(r['start'])]=[float(r[f]) for f in fields]
  for key in list(d):
   for seed in '012':
    if key[:-1]+(seed,) not in d:d[key[:-1]+(seed,)]=np.full_like(d[key],np.nan)
  index=sorted(d);n=len(index);assert n%3==0
  if 'D' in fields:write(out/'contact_totals.csv',[dict(**dict(zip(idx,t)),starts=int((v[:,0]>0).sum()),**dict(zip(fields,v.sum(0)))) for t,v in d.items()])
  results=[]
  for left in range(0,n,96):
   arr=np.stack([d[t] for t in index[left:left+96]])
   vals={t:draw@arr[:,:,i].T for i,t in enumerate(fields)}
   for metric,x in calc(vals).items():
    for j in range(0,x.shape[1],3):
     seq=index[left+j:left+j+3];assert len({r[:-1] for r in seq})==1 and [r[-1] for r in seq]==list('012')
     for i,r in enumerate(seq):
      if np.isfinite(x[0,j+i]):results.append(dict(**dict(zip(idx,r)),metric=metric,**interval(x[:,j+i])))
     if not np.isfinite(x[0,j:j+3]).all():continue
     results.append(dict(**dict(zip(idx[:-1],seq[0][:-1])),seed='mean',metric=metric,sd=x[0,j:j+3].std(ddof=1),**interval(x[:,j:j+3].mean(1))))
  return results
 def cal(v):return dict(rmse=np.sqrt(div(v['sse'],v['n'])),mae=div(v['sae'],v['n']))
 def en(v):return dict(R=div(v['R'],v['n']),P=div(v['P'],v['n']),rho=div(v['R'],v['D']),response=div(v['L'],v['R']))
 write(out/'contact_summary.csv',pooled(energy,'model color center group seed'.split(),['n','R','P','D','L'],en))
 write(out/'probe_summary.csv',pooled(join('errors'),'model color mode source target group seed'.split(),['n','sse','sae'],cal))
if __name__=='__main__':main()
