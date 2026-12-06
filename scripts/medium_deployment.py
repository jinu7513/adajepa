"""Bounded Medium epoch20 deployment; immutable inputs and exclusive queue admission."""
import argparse, fcntl, hashlib, json, os, pickle, shutil, subprocess, sys, time
from pathlib import Path
LIVE=Path('/home/jinwoo/adajepa-point-maze')
DATA=Path('/home/jinwoo/adajepa-experiments/data_full/point_maze_medium')
DEST=LIVE/'eval_outputs/paper_b_deployment_20261206'
QUEUE=Path('/home/jinwoo/adajepa-visual-robustness/long_training_20261202')
MODELS=('D0','D7','S7','C7','S0','C0')
def read(p): return json.loads(Path(p).read_text())
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
 return h.hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def immutable(p,v):
 if Path(p).exists():
  if read(p)!=v: raise RuntimeError('Immutable file differs: '+str(p))
 else: save(p,v)
def array_hash(a):
 import numpy as np
 return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def arguments(model,color,output):
 return ['--config-name','adajepa_plan_cem_maze',f'ckpt_base_path={LIVE}/outputs/epochs20/{model}',f'model_name={model}','model_epoch=20','seed=100','n_evals=50','goal_source=hard',f'eval_data_path={DATA}', 'env_kwargs_override=null' if color=='default' else 'env_kwargs_override={color: redBlock}',f'hydra.run.dir={output}','+wandb_logging=false']
def terminal(path):
 latest={};path=Path(path)
 for line in (path/'per_iter_logs.json').read_text().splitlines():
  r=json.loads(line);i=int(r['sample_idx']);prev=latest.get(i)
  if type(r['success']) is not bool or r['step']!=(prev['step']+1 if prev else 1) or not 1<=r['step']<=20 or (prev and prev['success']):raise ValueError('Invalid replan history')
  latest[i]=r
 if sorted(latest)!=list(range(50)) or any(not r['success'] and r['step']!=20 for r in latest.values()):raise ValueError('Incomplete outcomes')
 n=sum(r['success'] for r in latest.values());final=[json.loads(s) for s in (path/'logs.json').read_text().splitlines() if s.strip()];final=[r for r in final if 'final_eval/success_rate' in r]
 if not final or abs(final[-1]['final_eval/success_rate']-n/50)>1e-6:raise ValueError('Summary mismatch')
 return n

def prepare():
 import numpy as np, torch, hydra, gym
 from omegaconf import OmegaConf
 sys.path.insert(0,str(LIVE));import plan
 DEST.mkdir(parents=True,exist_ok=True)
 w=plan.PlanWorkspace.__new__(plan.PlanWorkspace);w.eval_seed=[100*n+1 for n in range(50)]
 start,goal=w._sample_point_maze_hard_states()
 targets=dict(eval_seed=w.eval_seed,state_0=start.tolist(),state_g=goal.tolist(),renders={})
 # Feasibility means connected free cells, not proven reachability within100 controls.
 env=gym.make('point_maze_medium');base=env.unwrapped
 cells=set(map(tuple,plan.POINT_MAZE_MEDIUM_HARD_ALL_CELLS.astype(int)))
 assert all(base.maze_arr[x,y]!=10 for x,y in cells)
 seen={next(iter(cells))};todo=list(seen)
 while todo:
  x,y=todo.pop()
  for v in [(x+1,y),(x-1,y),(x,y+1),(x,y-1)]:
   if v in cells and v not in seen:seen.add(v);todo.append(v)
 assert seen==cells
 assert np.all(np.linalg.norm(start[:,:2]-goal[:,:2],axis=1)>2)
 for color in ['default','redBlock']:
  base.update_env({'color':color});result={}
  for label,states in [('state_0',start),('state_g',goal)]:
   images=[]
   for seed,state in zip(w.eval_seed,states):
    obs,actual=base.prepare(seed,state)
    assert np.allclose(actual,state) and np.allclose(obs['proprio'],state)
    images.append(array_hash(obs['visual']))
   result[label]=images
  targets['renders'][color]=result
 assert all(a!=b for a,b in zip(targets['renders']['default']['state_0'],targets['renders']['redBlock']['state_0']))
 assert base.eval_state(goal[0],goal[0])['success']
 assert not base.eval_state(goal[0],goal[0]+np.array([.51,0,0,0]))['success']
 env.close();immutable(DEST/'targets.json',targets)
 cells_out=[];configs={};checkpoint_meta={}
 for model in MODELS:
  run=LIVE/'outputs/epochs20'/model;cp=run/'checkpoints/model_20.pth'
  blob=torch.load(cp,map_location='cpu',weights_only=False)
  assert blob['epoch']==20 and blob['optimizer_steps']>0
  checkpoint_meta[model]=dict(epoch=20,optimizer_steps=blob['optimizer_steps'],sha256=digest(cp));del blob
  for color in ['default','redBlock']:
   output=DEST/model/color;cid=f'medium_deploy_{model}_{color}'
   with hydra.initialize_config_dir(config_dir=str(LIVE/'conf'),version_base='1.1'):
    cfg=hydra.compose(config_name='adajepa_plan_cem_maze',overrides=arguments(model,color,output)[2:])
   assert cfg.planner.adapt.finetune_encoder and cfg.planner.adapt.steps==1 and cfg.objective.alpha==0
   assert Path(cfg.ckpt_base_path,'hydra.yaml').exists()
   configs[cid]=OmegaConf.to_container(cfg,resolve=True)
   cells_out.append(dict(id=cid,model=model,color=color,output=str(output),arguments=arguments(model,color,output)))
 pins={}
 files=[LIVE/'plan.py',LIVE/'utils.py',LIVE/'maze_python.sh',LIVE/'conf/adajepa_plan_cem_maze.yaml',DEST/'targets.json']
 for folder in ['planning','models','env','datasets']:
  files+=list((LIVE/folder).rglob('*.py'))
 for name in MODELS: files += [LIVE/'outputs/epochs20'/name/'hydra.yaml',LIVE/'outputs/epochs20'/name/'checkpoints/model_20.pth']
 files += [DATA/n for n in ['manifest.json','normalization.pth','states.pth','actions.pth','seq_lengths.pth']]
 for f in files:pins[str(f)]=digest(f)
 protocol=dict(date='2026-12-06',models=list(MODELS),epoch=20,training_seed=0,evaluation_seed=100,n_evals=50,cells=cells_out,pinned_files=pins,runner_sha256=digest(__file__),checkpoint_meta=checkpoint_meta,notes='Original CEM: encoder+predictor adaptation, visual-only objective alpha0, proprio input retained. No training, no layout shift. First D0/default cell gates remaining cells on technical completion, never on success rate.')
 immutable(DEST/'resolved_configs.json',configs);protocol['pinned_files'][str(DEST/'resolved_configs.json')]=digest(DEST/'resolved_configs.json')
 immutable(DEST/'protocol.json',protocol)
 if (DEST/'runner.py').exists():assert digest(DEST/'runner.py')==protocol['runner_sha256']
 else:shutil.copyfile(__file__,DEST/'runner.py')
 save(DEST/'preflight.json',dict(state='passed',checkpoint_count=6,resolved_configs=12,paired_tasks=50,rendered_images=200,connected_free_cells=len(cells),success_xy_threshold=.5,reachability_within_budget='not established',new_gpu_work=False))
 print('Prepared12 cells;200 renders and6 final checkpoints validated')

def validate(p):
 if digest(__file__)!=p['runner_sha256']:raise RuntimeError('Runner changed')
 for file,h in p['pinned_files'].items():
  if digest(file)!=h:raise RuntimeError('Pinned input changed: '+file)
def register():
 p=read(DEST/'protocol.json');assert read(DEST/'preflight.json')['state']=='passed'
 assert digest(DEST/'runner.py')==p['runner_sha256']
 jobs=[]
 for i,c in enumerate(p['cells']):
  jobs.append(dict(id=c['id'],family='separation',priority=180+i,command=['bash',str(LIVE/'maze_python.sh'),str(DEST/'runner.py'),'run','--cell',c['id']],cwd=str(LIVE),completion=str(Path(c['output'])/'complete.json'),completion_kind='json_complete',env={'ADAJEPA_QUEUE_OWNS_GPU':'1'},depends=[] if i==0 else [p['cells'][0]['id']],authorization='December6 user requested PointMaze deployment; six completed epoch20 models, default/red50 tasks, seed100. Existing jobs not preempted.'))
 immutable(QUEUE/'medium_deployment_jobs.json',jobs);print('Registered12 exclusive evaluation jobs')
def plan_entry(cid):
 import numpy as np
 sys.path.insert(0,str(LIVE));import plan
 p=read(DEST/'protocol.json');c=next(c for c in p['cells'] if c['id']==cid);expected=read(DEST/'targets.json')
 original=plan.PlanWorkspace.prepare_targets
 def checked(self):
  original(self)
  for key in ['state_0','state_g']:
   assert np.array_equal(getattr(self,key),np.array(expected[key])),'Hard task changed'
  for key,obs in [('state_0',self.obs_0),('state_g',self.obs_g)]:
   assert [array_hash(v[0]) for v in obs['visual']]==expected['renders'][c['color']][key],'Appearance/target render mismatch'
  save(Path.cwd()/'targets_verified.json',dict(state='passed',tasks=50,color=c['color'],target_sha256=digest(DEST/'targets.json')))
 plan.PlanWorkspace.prepare_targets=checked
 # Capture the existing final evaluator replay; do not add actions or alter scoring.
 original_eval=plan.PlanEvaluator.eval_actions
 def capture(self,actions,action_len=None,filename='output',save_video=False):
  result=original_eval(self,actions,action_len,filename,save_video)
  if filename=='output_final':
   logs,success,obs,states=result
   np.savez_compressed('physical_trajectories.npz',actions=actions.detach().cpu().numpy(),action_len=action_len,states=states,success=success,state_0=self.state_0,state_g=self.state_g)
  return result
 plan.PlanEvaluator.eval_actions=capture
 sys.argv=[str(LIVE/'plan.py'),'--config-path',str(LIVE/'conf')]+c['arguments'];plan.main()
def run(cid):
 p=read(DEST/'protocol.json');c=next(c for c in p['cells'] if c['id']==cid)
 gpu=os.environ.get('CUDA_VISIBLE_DEVICES');s=read(QUEUE/'jobs'/cid/'status.json')
 if os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')!='1' or gpu not in ['0','1','2'] or s.get('state')!='running' or s.get('pid')!=os.getppid() or str(s.get('gpu'))!=gpu:raise RuntimeError('Exclusive queue admission required')
 validate(p);out=Path(c['output']);out.mkdir(parents=True,exist_ok=True)
 with (out/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (out/'complete.json').exists():
   assert read(out/'complete.json')['protocol_sha256']==digest(DEST/'protocol.json');terminal(out);return
  if any(x.name!='.run.lock' for x in out.iterdir()):raise RuntimeError('Partial output preserved; manual inspection required')
  start=time.time();save(out/'execution.json',dict(cell=c,gpu=gpu,started=start))
  with (out/'eval.log').open('w') as f:
   subprocess.run(['bash',str(LIVE/'maze_python.sh'),str(DEST/'runner.py'),'plan','--cell',cid],cwd=LIVE,stdout=f,stderr=subprocess.STDOUT,check=True)
  n=terminal(out);assert read(out/'targets_verified.json')['state']=='passed'
  import numpy as np
  with np.load(out/'physical_trajectories.npz',allow_pickle=False) as f:
   assert f['states'].shape[0]==50 and np.isfinite(f['states']).all() and int(f['success'].sum())==n
  validate(p)
  save(out/'complete.json',dict(state='complete',model=c['model'],color=c['color'],epoch=20,evaluation_seed=100,training_seed=0,episodes=50,successes=n,protocol_sha256=digest(DEST/'protocol.json'),checkpoint_sha256=p['checkpoint_meta'][c['model']]['sha256'],elapsed_seconds=time.time()-start))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','register','run','plan']);a.add_argument('--cell');args=a.parse_args()
 if args.mode=='prepare':prepare()
 elif args.mode=='register':register()
 elif args.mode=='plan':plan_entry(args.cell)
 else:run(args.cell)
