from dispatch import *
from deployment import interval
def check():
 check_duplicate()
 jobs=read(E/'queue.json')['jobs']
 assert len(jobs)==len(set(j['id'] for j in jobs))==8
 assert all(j['state'] in ['deferred','prepared'] for j in jobs[4:])
 if not all(j['state']=='verified' for j in jobs[:4]):assert all(j['state']=='deferred' for j in jobs[4:])
 for j,r in zip(jobs,reservations()):
  assert all(j[k]==v for k,v in r.items())
 w=weights(ev.episodes)
 np.testing.assert_allclose(w.sum(1),1.)
 for e in set(ev.episodes):
  z=w[:,np.array(ev.episodes)==e]
  assert (z==z[:,:1]).all()
 cells=rows(D/'success.csv');tasks=rows(D/'tasks.csv')
 v={}
 for r in cells:
  k=r['model'],r['color']
  assert k not in v
  obs=[t for t in tasks if (t['model'],t['color'])==k]
  assert len(obs)==50 and all(t['checkpoint']==r['checkpoint'] for t in obs)
  assert [{a:int(t[a]) for a in ev.tasks[0]} for t in obs]==ev.tasks
  x=np.array([int(t['success']) for t in obs])
  assert set(x)<={0,1} and x.sum()==int(r['successes'])
  v[k]=x*100.
  np.testing.assert_allclose(float(r['estimate']),v[k].mean())
 for m in models[:2]:
  if all((m+'-SG',c) in v for c in colors):
   def gap(a):return v[a,'default']-v[a,'redBlock']
   result=interval(gap(m+'-SG')-gap(m),w)
   effect=next(r for r in rows(D/'effects.csv') if r['regime']==m and r['contrast']=='gap_SG_minus_ON')
   for k in result:np.testing.assert_allclose(result[k],float(effect[k]))
 for m in models:
  if not ready(m):continue
  a=[r for r in rows(D/'diagnostics.csv') if r['model']==m]
  assert len(a)==2
  for r in a:
   for c in 'DR':np.testing.assert_allclose(float(r[c+('Q' if r['bank']=='temporal' else 'NSE')]),float(r[c+'_num'])/float(r[c+'_den']))
   np.testing.assert_allclose(float(r['NSE']),float(r['error'])/float(r['actual']))
  assert len([r for r in rows(D/'readout.csv') if r['model']==m and r['n']=='270'])==10
  for c in colors:
   rr=[r for r in rows(D/'ranking_starts.csv') if (r['model'],r['color'])==(m,c)]
   assert len(rr)==15 and all(0<=float(r['native'])<=1.000001 and float(r['physical'])>=0 for r in rr)
   if c=='redBlock':
    ref=next(r for r in rows(Y/f'endpoint_{m}.csv' if '-' in m else N/'mechanism.csv') if r['model']==m and r['seed']=='0' and r['mode']=='joint' and r['bank']=='H1')
    np.testing.assert_allclose(np.mean([float(r['native']) for r in rr]),float(ref['native']),atol=.0001)
 print('PASS',len(cells),'deployment cells',len(tasks),'outcomes',len(jobs),'reservations')
if __name__=='__main__':check()
