"""One held-out Medium layout plus SNP1/SNP5; no live source modifications."""
import argparse, importlib.util, json, os, shutil, sys
from pathlib import Path
BASE_ROOT=Path('/home/jinwoo/adajepa-point-maze/eval_outputs/paper_b_deployment_20261206')
spec=importlib.util.spec_from_file_location('medium_base',BASE_ROOT/'runner.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
DEST=b.LIVE/'eval_outputs/paper_b_ood_deployment_20261206'
CONDITIONS=('snp1','snp5','medium_eval')
NOISE_SEED=20261206

def bind():
 b.DEST=DEST;b.validate=validate

def layout_override(layout):
 assert '"' not in layout
 return 'env_kwargs_override={maze_spec: "'+layout+'"}'

def get_arguments(model,condition,output,layout):
 args=b.arguments(model,'default',output)
 if condition=='medium_eval':args[args.index('env_kwargs_override=null')]=layout_override(layout)
 else:args+=['+ood_corruption='+condition,'+corruption_seed='+str(NOISE_SEED)]
 return args

def distance(cells,a,z):
 seen={a:0};todo=[a]
 for u in todo:
  if u==z:return seen[u]
  for v in [(u[0]+1,u[1]),(u[0]-1,u[1]),(u[0],u[1]+1),(u[0],u[1]-1)]:
   if v in cells and v not in seen:seen[v]=seen[u]+1;todo.append(v)
 raise ValueError('Disconnected endpoints')

def corrupt_endpoints(obs,condition,key):
 if condition=='medium_eval':return obs
 import numpy as np
 from planning.image_corruption import corrupt_obs_dict
 out=dict(obs);out['visual']=np.concatenate([corrupt_obs_dict({k:v[i:i+1] for k,v in obs.items()},condition,seed=NOISE_SEED+(100*i+1)*100003+(0 if key=='state_0' else 1))['visual'] for i in range(50)])
 return out

def prepare():
 import numpy as np, hydra, gym
 from omegaconf import OmegaConf
 sys.path.insert(0,str(b.LIVE));import plan
 from env.pointmaze.maze_model import MEDIUM_MAZE,MEDIUM_MAZE_EVAL,parse_maze,WALL
 base_protocol=b.read(BASE_ROOT/'protocol.json');base_targets=b.read(BASE_ROOT/'targets.json')
 assert b.digest(BASE_ROOT/'runner.py')==base_protocol['runner_sha256']
 DEST.mkdir(parents=True,exist_ok=True)
 all_targets={};layout=MEDIUM_MAZE_EVAL;assert layout!=MEDIUM_MAZE
 original_cells=plan.POINT_MAZE_MEDIUM_HARD_ALL_CELLS.copy()
 for condition in CONDITIONS:
  maze=layout if condition=='medium_eval' else MEDIUM_MAZE
  arr=parse_maze(maze);free=set(map(tuple,np.argwhere(arr!=WALL)))
  plan.POINT_MAZE_MEDIUM_HARD_ALL_CELLS=np.array(sorted(free),dtype=np.float32) if condition=='medium_eval' else original_cells
  w=plan.PlanWorkspace.__new__(plan.PlanWorkspace);w.eval_seed=base_targets['eval_seed'];start,goal=w._sample_point_maze_hard_states()
  if condition!='medium_eval':
   assert np.array_equal(start,np.array(base_targets['state_0'])) and np.array_equal(goal,np.array(base_targets['state_g']))
  graph_distances=[distance(free,tuple(np.rint(a[:2]).astype(int)),tuple(np.rint(z[:2]).astype(int))) for a,z in zip(start,goal)]
  env=gym.make('point_maze_medium',maze_spec=maze);e=env.unwrapped
  target=dict(state_0=start.tolist(),state_g=goal.tolist(),eval_seed=w.eval_seed,free_cells=[[int(x),int(y)] for x,y in sorted(free)],graph_distances=graph_distances,renders={},corrupted_renders={})
  for key,states in [('state_0',start),('state_g',goal)]:
   visuals=[];proprios=[]
   for seed,state in zip(w.eval_seed,states):
    obs,s=e.prepare(seed,state);assert np.allclose(s,state) and np.allclose(obs['proprio'],state)
    visuals.append(obs['visual']);proprios.append(obs['proprio'])
   obs={'visual':np.array(visuals)[:,None], 'proprio':np.array(proprios)[:,None]}
   corrupted=corrupt_endpoints(obs,condition,key)
   assert np.array_equal(corrupted['proprio'],obs['proprio'])
   target['renders'][key]=[b.array_hash(v[0]) for v in obs['visual']]
   target['corrupted_renders'][key]=[b.array_hash(v[0]) for v in corrupted['visual']]
   if condition!='medium_eval':
    assert target['renders'][key]==base_targets['renders']['default'][key]
    assert all(x!=y for x,y in zip(target['renders'][key],target['corrupted_renders'][key]))
    assert np.array_equal(corrupted['visual'],corrupt_endpoints(obs,condition,key)['visual'])
  env.close();all_targets[condition]=target
 plan.POINT_MAZE_MEDIUM_HARD_ALL_CELLS=original_cells
 b.immutable(DEST/'targets.json',all_targets)
 configs={};cells=[]
 for model in b.MODELS:
  for condition in CONDITIONS:
   out=DEST/model/condition;cid=f'medium_ood_{model}_{condition}'
   args=get_arguments(model,condition,out,layout)
   with hydra.initialize_config_dir(config_dir=str(b.LIVE/'conf'),version_base='1.1'):
    cfg=hydra.compose(config_name='adajepa_plan_cem_maze',overrides=args[2:])
   assert cfg.planner.adapt.finetune_encoder and cfg.objective.alpha==0
   if condition=='medium_eval':assert cfg.env_kwargs_override.maze_spec==layout
   configs[cid]=OmegaConf.to_container(cfg,resolve=True)
   cells.append(dict(id=cid,model=model,color=condition,output=str(out),arguments=args))
 b.immutable(DEST/'resolved_configs.json',configs)
 pins=dict(base_protocol['pinned_files'])
 for p in [BASE_ROOT/'runner.py',BASE_ROOT/'protocol.json',DEST/'targets.json',DEST/'resolved_configs.json']:pins[str(p)]=b.digest(p)
 for p,h in pins.items():assert b.digest(p)==h,p
 protocol=dict(date='2026-12-06',models=list(b.MODELS),conditions=list(CONDITIONS),epoch=20,training_seed=0,evaluation_seed=100,n_evals=50,noise_seed=NOISE_SEED,maze_spec=layout,cells=cells,pinned_files=pins,checkpoint_meta=base_protocol['checkpoint_meta'],runner_sha256=b.digest(__file__),notes='Three added conditions,18 cells900 tasks. Existing default/red protocol unchanged. Medium_eval is one predefined held-out layout with its own valid start/goal bank, not paired physical tasks with original Medium. SNP uses original Medium targets; initial,goal and feedback images corrupted; proprio unchanged.')
 b.immutable(DEST/'protocol.json',protocol)
 if (DEST/'runner.py').exists():assert b.digest(DEST/'runner.py')==protocol['runner_sha256']
 else:shutil.copyfile(__file__,DEST/'runner.py')
 b.save(DEST/'preflight.json',dict(state='passed',configs=18,tasks_per_condition=50,rendered_endpoints=300,noise_deterministic=True,proprio_unchanged=True,snp_targets_match_default=True,all_layout_pairs_connected=True,layout_free_cells=len(all_targets['medium_eval']['free_cells']),layout_bfs_distance_range=[min(all_targets['medium_eval']['graph_distances']),max(all_targets['medium_eval']['graph_distances'])],budget_reachability='not established',gpu_work=False))
 print('Prepared18 additional cells; no GPU launched')

def validate(p):
 if b.digest(__file__)!=p['runner_sha256']:raise RuntimeError('Extension runner changed')
 for f,h in p['pinned_files'].items():
  if b.digest(f)!=h:raise RuntimeError('Pinned input changed: '+f)

def register():
 p=b.read(DEST/'protocol.json');assert b.read(DEST/'preflight.json')['state']=='passed'
 assert b.digest(DEST/'runner.py')==p['runner_sha256']
 jobs=[]
 for i,c in enumerate(p['cells']):
  deps=['medium_deploy_D0_default']
  if c['model']!='D0':deps.append('medium_ood_D0_'+c['color'])
  jobs.append(dict(id=c['id'],family='separation',priority=192+i/100,command=['bash',str(b.LIVE/'maze_python.sh'),str(DEST/'runner.py'),'run','--cell',c['id']],cwd=str(b.LIVE),completion=str(Path(c['output'])/'complete.json'),completion_kind='json_complete',env={'ADAJEPA_QUEUE_OWNS_GPU':'1'},depends=deps,authorization='User explicitly requested one maze-layout change and SNP on December6; six existing epoch20 models,50 tasks each per SNP1/SNP5/medium_eval. No additional training.'))
 b.immutable(b.QUEUE/'medium_ood_deployment_jobs.json',jobs);print('Registered18 additional deployment jobs')

def plan_entry(cid):
 import numpy as np
 sys.path.insert(0,str(b.LIVE));import plan
 p=b.read(DEST/'protocol.json');c=next(c for c in p['cells'] if c['id']==cid);cond=c['color'];expected=b.read(DEST/'targets.json')[cond]
 if cond=='medium_eval':plan.POINT_MAZE_MEDIUM_HARD_ALL_CELLS=np.array(expected['free_cells'],dtype=np.float32)
 original=plan.PlanWorkspace.prepare_targets
 def checked(self):
  original(self)
  for key in ['state_0','state_g']:assert np.array_equal(getattr(self,key),np.array(expected[key])),'Physical targets changed'
  for key,name in [('state_0','obs_0'),('state_g','obs_g')]:
   obs=getattr(self,name);assert [b.array_hash(v[0]) for v in obs['visual']]==expected['renders'][key],'Uncorrupted render mismatch'
   changed=corrupt_endpoints(obs,cond,key);assert [b.array_hash(v[0]) for v in changed['visual']]==expected['corrupted_renders'][key]
   setattr(self,name,changed)
  b.save(Path.cwd()/'targets_verified.json',dict(state='passed',tasks=50,condition=cond,target_sha256=b.digest(DEST/'targets.json')))
 plan.PlanWorkspace.prepare_targets=checked
 original_eval=plan.PlanEvaluator.eval_actions
 def capture(self,actions,action_len=None,filename='output',save_video=False):
  result=original_eval(self,actions,action_len,filename,save_video)
  if filename=='output_final':
   logs,success,obs,states=result
   np.savez_compressed('physical_trajectories.npz',actions=actions.detach().cpu().numpy(),action_len=action_len,states=states,success=success,state_0=self.state_0,state_g=self.state_g)
  return result
 plan.PlanEvaluator.eval_actions=capture
 sys.argv=[str(b.LIVE/'plan.py'),'--config-path',str(b.LIVE/'conf')]+c['arguments'];plan.main()
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','register','run','plan']);a.add_argument('--cell');args=a.parse_args()
 if args.mode=='prepare':prepare()
 elif args.mode=='register':register()
 elif args.mode=='plan':plan_entry(args.cell)
 else:bind();b.run(args.cell)
