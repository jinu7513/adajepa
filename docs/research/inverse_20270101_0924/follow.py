"""Read completed jobs only. No scheduler writes and no GPU or planner invocation."""
from base import *
from inventory01 import audit,status
def readiness():
 req=[(m,i,k) for m in ['S4','S5','D4','D5','D6'] for i in [1,2] for k in ((['fit','selection','panel'] if m[0]=='S' else ['panel'])+p.colors)]
 return [(m,i,k,status(m,i,k)) for m,i,k in req]
def snapshot():
 rows0=readiness()
 write(I/'watch.csv',[dict(model=m,seed=i,kind=k,state=v) for m,i,k,v in rows0])
 return ident(rows0)
def run(*args):
 subprocess.run([str(M/'cpu'),str(I/args[0]),*map(str,args[1:])],check=True,cwd=I)
def update():
 before=rows(I/'watch.csv');now=readiness()
 if ident(now)==ident([(t['model'],int(t['seed']),t['kind'],t['state']) for t in before]):return
 live=[];changed=False
 for m,i in [(m,i) for m in ('S4','S5') for i in (1,2)]:
  if status(m,i,'selection')!='done':continue
  r=audit(m,i);assert r['gate']=='pass'
  live.append(r)
  if not (store/f'probes_{m}_{i}.csv').exists():
   run('encode.py',m,i);run('probes.py',m,i)
 for m,i,k,v in now:
  if v=='done' and not any(t['model']==m and int(t['seed'])==i and t['kind']==k and t['state']=='done' for t in before):changed=True
 if changed:
  for script in ['deploy.py','response.py','stats.py','verify.py','cross.py']:run(script)
 if live:write(I/'additional_inventory.csv',live)
 snapshot()
if __name__=='__main__':
 if sys.argv[1]=='initial':assert not (I/'watch.csv').exists();snapshot()
 elif sys.argv[1]=='update':update()
 elif sys.argv[1]=='done':sys.exit(0 if all(x[3]=='done' for x in readiness()) else 1)
