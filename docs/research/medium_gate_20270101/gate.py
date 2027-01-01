from common01 import *
import math,statistics
def gate(counts):
 keys=[(n,m,s) for n in ('release','D0') for m in targets for s in seeds]
 assert all(k in keys and type(v)==int and 0<=v<=50 for k,v in counts.items())
 if len(counts)<len(keys):return 'pending'
 return 'pass' if all(sum(counts[n,m,s] for s in seeds)>=limit for n in ('release','D0') for m,limit in targets.items()) else 'hold'
def check_eval(n,m,s,folder=None):
 f=folder or result(n,m,s)
 meta=get(f/'protocol.json');cfg=settings(m,s);cfg['saved_folder']=str(f)
 assert meta['config']==cfg and meta['smoke']==False and meta['checkpoint']==str(checkpoint(n))
 h=get(Q/'released_trial.json')['model'] if n=='release' else get(output/'D0/complete.json')['sha256']
 assert meta['digest']==h
 tasks=[a for a in get(E/'tasks.json') if a['seed']==s]
 outcomes=get(f/'outcomes.json')
 assert len(outcomes)==len(tasks)==50
 for a,r in zip(tasks,outcomes):
  assert all(r[k]==v for k,v in a.items())
  assert r['iterations'] in range(1,21) and r['success'] in [0,1] and math.isfinite(r['xy']) and bool(r['success'])==(r['xy']<.5)
  assert r['success'] or r['iterations']==20
 return outcomes
def evidence():
 counts={};records=[];pixels={};tab=[]
 for n in ('release','D0'):
  for m,limit in targets.items():
   vals=[]
   for s in seeds:
    f=result(n,m,s)
    if not (f/'verified.json').exists():continue
    assert get(f/'verified.json')['digest']==sha(f/'outcomes.json')
    v=check_eval(n,m,s)
    for r in v:
     key=(s,r['task']);rgb=[r['start_hash'],r['goal_hash']]
     assert pixels.setdefault(key,rgb)==rgb
     records.append(dict(model=n,mode=m,**r))
    count=sum(r['success'] for r in v)
    counts[n,m,s]=count;vals.append(count)
    tab.append(dict(model=n,mode=m,seed=s,count=count,total=50,percent=2*count,sd='',required='',decision=''))
   if len(vals)==3:
    tab.append(dict(model=n,mode=m,seed='all',count=sum(vals),total=150,percent=sum(vals)/1.5,sd=statistics.stdev(vals)*2,required=limit,decision='pass' if sum(vals)>=limit else 'hold'))
 return gate(counts),tab,records
def selftest():
 c={(n,m,s):x for n in ['release','D0'] for m,v in targets.items() for s,x in zip(seeds,[40,40,v-80])}
 assert gate(c)=='pass'
 for k in c:
  assert gate({**c,k:c[k]-1})=='hold'
  assert gate({j:x for j,x in c.items() if j!=k})=='pending'
if __name__=='__main__':selftest();print(evidence()[0])
