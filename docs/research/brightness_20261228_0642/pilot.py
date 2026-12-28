import sys,os
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'replication_20261227_2156'))
from common27 import *
import protocol as p,yaml,pickle
paints={4:'#267C99',12:'#39BAE6'}
cells=[(m,k) for m in ('S7','C7') for k in paints]
def name(m,k):return f'{m}_0_H195V{60 if k==4 else 90}'
def target(m,k):return O/'jobs'/name(m,k)
def command(m,k):
 cmd=p.command(m,'redBlock',target(m,k))
 cmd[cmd.index('env_kwargs_override={color: Red}')]='env_kwargs_override={color: "'+paints[k]+'"}'
 return cmd
def config(m,k):return dict(p.config(m,'redBlock'),env_kwargs_override={'color':paints[k]})
def smoke():
 lockplan();p.preflight()
 print('tasks',len(p.ev.tasks),p.ev.tasks[0],flush=True)
 from env.pusht.pusht_wrapper import PushTWrapper
 seg=pickle.load(open(p.ev.base.TARGETS,'rb'))['segments']
 for k,rgb in paints.items():
  v=rows(X/'colors.csv')[k];assert v['hex']==rgb and v['preselect']=='1' and v['hue']=='195'
 envs=[PushTWrapper(color=c) for c in paints.values()]
 for t in p.ev.tasks:
  v=seg[t['segment_index']];init=np.r_[v['states'][0],[0.,0.]]
  for e in envs:e.update_env(dict(shape=v['shape']))
  for step in [None,v['actions'][0]/100.]:
   pair=[e.prepare(t['rollout_and_planner_seed'],init) if step is None else e.step(step) for e in envs]
   a,b=[x[0] for x in pair];assert np.array_equal(a['proprio'],b['proprio']) and not np.array_equal(a['visual'],b['visual'])
   for e,c in zip(envs,paints.values()):
    assert all(tuple(s.color)[:3]==tuple(bytes.fromhex(c[1:])) for s in e.block.shapes)
 for m,k in cells:
  assert path(m)==p.run(m) and sha(p.ck(m))==p.old[m,'default']['checkpoint']==p.old[m,'redBlock']['checkpoint']
  cmd=command(m,k)
  x=subprocess.check_output(cmd+['--cfg','job'],cwd=L,env=dict(p.n.env,CUDA_VISIBLE_DEVICES=''),text=True)
  assert yaml.safe_load(x)==config(m,k)
  print(name(m,k),'ok')
 save(here/'preflight.json',dict(time=stamp(),plan=sha(here/'PLAN.md'),script=sha(__file__),tasks=ident(p.ev.tasks),checkpoint={m:sha(p.ck(m)) for m in ['S7','C7']},commands=[command(m,k) for m,k in cells]))
if __name__=='__main__' and sys.argv[1]=='smoke':smoke()
