"""Resolve deferred jobs only. Never launch a planner."""
from base4 import *
import eval15 as e,shlex,yaml
jobs=[]
for i in range(3):
 for m in ['D7','S7','C7']:
  jobs.append((m,i,'violet',1))
for m in ['C3','C7']:
 for q in [1,read('scale_lock.json')['multiplier']]:
  jobs.append((m,0,'redBlock',q if m=='C3' else 1/q))
out=[];checks={}
for m,i,c,q in jobs:
 dest=K/'deferred'/f'{m}_{i}_{c}_{"base" if q==1 else "scaled"}'
 args=e.base.command(str(folder(m,i)),'redBlock',100,dest)
 if c=='violet':args[args.index('env_kwargs_override={color: Red}')]='env_kwargs_override={color: "#823EB5"}'
 args[args.index('objective.alpha=1')]=f'objective.alpha={1/q}'
 key=c,q
 if key not in checks:
  r=subprocess.check_output(args+['--cfg','job','--resolve'],text=True,cwd=L,env=dict(os.environ,DATASET_DIR=str(H/'adajepa-experiments/data_full')))
  assert ('#823EB5' in r if c=='violet' else 'color: Red' in r) and 'mode: staged' in r and 'pair_episode_rng: true' in r
  checks[key]=hashlib.sha256(r.encode()).hexdigest()
 assert cp(m,i).exists()
 out.append(dict(claim='H4/B1' if c=='violet' else 'C2',scope='unfunded',model=m,seed=i,color=c,visual_multiplier=q,output=dest.name,command=shlex.join(args),template=checks[key]))
 print(dest.name)
write('deferred.csv',out)
