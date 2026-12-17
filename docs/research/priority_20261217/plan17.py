from paths17 import *
import itertools
# Original per-run definitions stay immutable. Materialize legacy job IDs once checkpoint hashes exist.
def layout():
 active=load(old/'manifest.json')['jobs'];review=load(old/'review.json')['jobs']
 acts=[dict(model=m,seed=i,kind=c,after=jid(m,i),key=f'{m}_{i}_{c}',eval_seed=100,protocol=digest(W/'joint_deployment_20261214/protocol.json')) for i in (1,2) for m in ('S6','C0','C6') for c in ('default','redBlock','diagnose')]
 for j in acts:
  j['reservation']=hashlib.sha256(json.dumps(j,sort_keys=True).encode()).hexdigest()
 return dict(amendment=digest(G/'AMENDMENT.md'),joint=digest(A17/'joint.json'),before=[j['key'] for j in active if j['state'] in ('running','queued')],review_before=[j['model']+'_'+j['kind']+'_'+str(j['seed']) for j in review if j['state']=='queued'],dependencies=acts,order=['P50','C7-SG','C7-ref','S7-SG','S7-ref','P23','Cycle','P25','P75','S5','S4'],joint_before=[j['id'] for j in load(old/manifest.name)],joint_after=[j['id'] for j in load(A17/'joint.json')])
def order17(night,review,policy):
 order=policy['order']
 deps={d['key']:k for k,d in enumerate(policy['dependencies'])}
 def rank(pair):
  typ,j=pair;m=j['model'];k=j['kind'];key=j.get('key')
  if key in deps:return (0,0 if k!='diagnose' else 1,deps[key])
  if m in order:return (1,order.index(m),['train','fit','diagnose','offline','default','redBlock'].index(k))
  return (2 if typ=='night' else 3,0,0)
 jobs=[(t,j) for t,l in [('night',night),('review',review)] for j in l]
 assert len(set(j['id'] for _,j in jobs))==len(jobs)
 return sorted(jobs,key=rank)
def label(t,j):return j['key'] if t=='night' else j['model']+'_'+j['kind']+'_'+str(j['seed'])
if __name__=='__main__':
 p=layout();assert len({d['reservation'] for d in p['dependencies']})==18
 dump(A17/'policy.json',p)
