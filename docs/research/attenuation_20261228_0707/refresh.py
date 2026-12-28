from common import *
import tempfile
sys.path.insert(0,str(deploy))
from report import build
from plots28 import deployment
def refresh(dest):
 locked()
 with tempfile.TemporaryDirectory(dir=cache) as d:
  tmp=Path(d);y,s,o,h=build(tmp)
  for name in ['reconciliation','discordance','summary','contrasts']:
   put(dest/f'deployment_{name}.csv',(tmp/f'{name}.csv').read_text())
  a=read(tmp/'validation.json')
  pins=locked()['pins']
  assert pins[str(deploy/'references.csv')]==sha(deploy/'references.csv')
  met={(r['model'],int(r['seed']),r['color']):r for r in rows(out/'metrics_by_seed.csv')}
  rec={(r['model'],int(r['seed']),r['color']):r for r in rows(tmp/'reconciliation.csv')}
  joined=[]
  for m,i in fits:
   for c in ['Default','Red','0','4','8','12']:
    t=m,i,c;v=met[t];ref=refs[m,i,'redBlock']['checkpoint']
    assert ref==pins[str(cp(m,i))]
    if t in y:assert len(y[t])==50 and set(y[t])<={0,1}
    joined.append(dict(model=m,seed=i,color=c,checkpoint=ref,status=rec[t]['status'] if t in rec else 'reference',count=int(y[t].sum()) if t in y else None,percent=100*y[t].mean() if t in y else None,**{k:v[k] for k in ['rho','rho_hat','U_D','response','tracking']}))
  write(dest/'deployment_join.csv',joined)
  pending=[r['id'] for r in rec.values() if r['status']!='completed']
  save(dest/'deployment_validation.json',dict(**a,pending=pending))
  deployment(joined,dest)
  print(a,'pending',pending)
if __name__=='__main__':
 d=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else out
 d.mkdir(exist_ok=True,parents=True);refresh(d)
