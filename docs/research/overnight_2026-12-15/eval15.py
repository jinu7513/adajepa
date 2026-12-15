from common15 import *
import pickle,functools,deploy
from omegaconf import OmegaConf as OC
base,ood=deploy.base,deploy.ood
colors=deploy.colors
proto=read(J/'protocol.json')
tasks=read(base.DEST/'protocol.json')['tasks']['100']
assert tasks==read(ood.DEST/'protocol.json')['tasks']['100']
episodes=[t['episode'] for t in tasks]
assert len(set(episodes))==48
physical={j['color']:j['physical'] for j in proto['jobs'] if j['eval']==100}
def runner(c):return base if c in base.COLORS else ood
@functools.lru_cache(None)
def checkpoint(m,i):
 h=sha(cp(m,i));f=folder(m,i)/'selection.json'
 if f.exists():assert h==read(f)['checkpoint_metrics']['5']['sha256']
 return h
def verify(m,i,c,p):
 cfg=OC.load(p/'.hydra/config.yaml')
 for k,v in base.SETTINGS.items():assert OC.select(cfg,k)==v,(k,v,OC.select(cfg,k))
 assert cfg.seed==100 and cfg.planner.adapt.pair_episode_rng and cfg.planner.adapt.probe_feedback
 assert cfg.planner.sub_planner.target.endswith('CEMPlanner') and cfg.planner._target_.endswith('AdaJEPAMPCPlanner')
 assert Path(cfg.ckpt_base_path).resolve()==folder(m,i).resolve()
 assert OC.load(folder(m,i)/'hydra.yaml').env.dataset.normalize_action
 assert Path(cfg.eval_data_path)==ood.target(c)
 assert (OC.select(cfg,'env_kwargs_override.color') in ('Red','redBlock'))==(c=='redBlock')
 if c.startswith('snp'):assert cfg.ood_corruption==c and cfg.ood_level==int(c[-1])/100 and cfg.corruption_seed==20261126
 else:assert not OC.select(cfg,'ood_corruption')
 r=runner(c)
 assert r.physical_targets(p/'plan_targets.pkl')==physical[c]
 h=checkpoint(m,i)
 if (p/'complete.json').exists():
  q=read(p/'complete.json');assert q['epoch']==5 and q['checkpoint_sha256']==h and q['episodes']==50
 elif str(p).startswith(str(Z)):
  assert read(p/'job.json')['checkpoint']==h
 else:assert read(p.parent/'complete.json')['checkpoint']==h
 return np.array(list(r.terminal_outcomes(p).values()),int)
def inventory():
 for f in set(map(ood.target,colors)):
  assert sha(f)==proto['pins'][str(f)]
  with f.open('rb') as stream:b=pickle.load(stream)['segments']
  assert base.task_indices(len(b),100)==[t['segment_index'] for t in tasks]
  for t in tasks:
   z=b[t['segment_index']];assert (z['ep_idx'],z['offset'])==(t['episode'],t['offset'])
 write('tasks.csv',tasks)
 candidates={(r['model'],0,r['condition']):Path(r['source']) for r in rows(R/'research_status_2026-12-02/deployment_cells.csv') if r['training_seed']=='0' and r['planner']=='cem' and r['adaptive']=='True' and r['source'] and r['condition'] in colors and r['model'][0] in 'DCS'}
 for r in rows(J/'cells.csv'):
  assert int(r['eval'])==100
  candidates[r['model'],int(r['train']),r['color']]=Path(r['path'])
 for f in Z.glob('eval/*/verified.json'):
  r=read(f);candidates[r['model'],r['seed'],r['color']]=Path(r['output'])
 raw=[];cells=[];rejected=[];values={}
 for (m,i,c),p in sorted(candidates.items()):
  try:x=verify(m,i,c,p)
  except Exception as e:
   import traceback
   rejected.append(dict(model=m,seed=i,color=c,path=p,error=traceback.format_exc()[-380:]));continue
  values[m,i,c]=x*100.
  key=dict(model=m,seed=i,color=c)
  cells.append(dict(**key,percent=x.mean()*100,checkpoint=checkpoint(m,i),source=p,config=sha(p/'.hydra/config.yaml'),physical=physical[c],gate=read(folder(m,i)/'selection.json')['selected_epoch'] if (folder(m,i)/'selection.json').exists() else 'NA'))
  raw.extend(dict(**key,**t,success=int(s)) for t,s in zip(tasks,x))
 write('cells.csv',cells);write('outcomes.csv',raw);save('rejected.json',rejected)
 for m,d,r in [('D0',66,6.7),('D7',90,8),('S7',87.3,77.3),('C7',84.7,78.7)]:
  for c,y in zip(colors,[d,r]):assert abs(np.mean([values[m,i,c] for i in range(3)])-y)<.051
 print(len(cells),'valid',len(rejected),'rejected')
 return values
if __name__=='__main__':inventory()
