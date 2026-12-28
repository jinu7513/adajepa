from common27 import *
import protocol as p
from schedule import config
lockplan()
plan=read(O/'handover.json')
assert len({j['id'] for j in plan})==len(plan)
assert len([j for j in plan if j['kind']=='fit'])==4
assert all(j['model'] not in ['S4','S5'] for j in plan)
for j in plan:
 for name,h in j.get('pins',{}).items():assert sha(name)==h
for m in ['S4','S5']:
 for i in (1,2):
  cmd=read(Z/'fits'/m/'job15.json')['spec']['args']
  cmd=[cmd[0],str(L/'train.py')]+[x.replace('seed=0',f'seed={i}').replace('seed0',f'seed{i}').replace(str(path(m)),str(path(m,i))) for x in cmd[3:]]
  assert not path(m,i).exists()
  f=O/f'cfg_{m}_{i}.yaml'
  with f.open('w') as out:subprocess.run(cmd+['--cfg','job'],stdout=out,cwd=L,check=True)
  a=config(f);b=config(path(m)/'hydra.yaml')
  b['training']['seed']=b['env']['dataset']['color_seed']=i
  assert a==b,{k:(a.get(k),b.get(k)) for k in set(a)|set(b) if a.get(k)!=b.get(k)}
save(M/'admission.json',dict(block2_composed_only=True,seed_only_change=True,handover=sha(O/'handover.json'),jobs=len(plan),training=4,training_conditional=2))
