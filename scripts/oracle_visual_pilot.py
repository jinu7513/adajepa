"""Bounded original-joint S7 visual-oracle MPC pilot, isolated from live sources."""
import argparse, contextlib, fcntl, hashlib, json, os, pickle, random, shutil, signal, subprocess, sys, time
from pathlib import Path
LIVE=Path('/home/jinwoo/adajepa-two-track')
ROOT=LIVE/'two_track_outputs/seed0_a5500/factorial16'
DEST=ROOT/'oracle_visual_pilot_20261206'
QUEUE=Path('/home/jinwoo/adajepa-visual-robustness/long_training_20261202')
PYTHON='/home/jinwoo/.venvs/adajepa/bin/python'
JOB='s7_visual_oracle_pilot_20261206'
N=8

def read(p):return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def immutable(p,x):
 if Path(p).exists():assert read(p)==x
 else:save(p,x)
def helper():
 sys.path.insert(0,str(DEST/'helpers'))
 import pusht_deployment_seeds as d
 return d

def arguments(color,arm,stage='deployment'):
 d=helper();p=read(DEST/'protocol.json');out=DEST/stage/(color+'_'+arm)
 args=d.command(Path(p['model_root']),color,100,out)[2:]
 replace={'n_evals=50':'n_evals=8','planner.adapt.steps=1':'planner.adapt.steps=0','planner.adapt.lr=0.0005':'planner.adapt.lr=0','planner.sub_planner.num_samples=200':'planner.sub_planner.num_samples=32','planner.sub_planner.topk=30':'planner.sub_planner.topk=5','planner.sub_planner.opt_steps=10':'planner.sub_planner.opt_steps=2','+planner.adapt.probe_feedback=true':'+planner.adapt.probe_feedback=false'}
 return [replace.get(x,x) for x in args]

def prepare(public):
 public=Path(public);DEST.mkdir(exist_ok=True);(DEST/'helpers').mkdir(exist_ok=True)
 for src,dst in [(Path(__file__),DEST/'runner.py'),(public/'scripts/pusht_deployment_seeds.py',DEST/'helpers/pusht_deployment_seeds.py')]:
  if dst.exists():assert digest(dst)==digest(src)
  else:shutil.copy2(src,dst)
 d=helper();rows=d.read(ROOT/'same_window_controls/manifest.json');row=next(x for x in rows if x['id']=='S7')
 # Use the same frozen joint checkpoint as the approved fresh study.
 fresh=read(ROOT/'matched_fresh_predictor_20261206/protocol.json');cp=Path(fresh['encoders']['S7']['path']);assert digest(cp)==fresh['encoders']['S7']['sha256']
 pins={str(cp):digest(cp),str(cp.parent.parent/'hydra.yaml'):digest(cp.parent.parent/'hydra.yaml'),str(d.TARGETS):digest(d.TARGETS),str(DEST/'runner.py'):digest(DEST/'runner.py'),str(DEST/'helpers/pusht_deployment_seeds.py'):digest(DEST/'helpers/pusht_deployment_seeds.py')}
 for folder in ('env','planning','models','conf','datasets'):
  for p in (LIVE/folder).rglob('*'):
   if p.suffix in ('.py','.yaml'):pins[str(p)]=digest(p)
 for n in ('plan.py','preprocessor.py','utils.py'):pins[str(LIVE/n)]=digest(LIVE/n)
 with d.TARGETS.open('rb') as f:bank=pickle.load(f)
 ids=random.Random(100).sample(list(range(len(bank['segments']))),N)
 p=dict(version='s7-visual-oracle-pilot-v1',authorization='User requested implementation and queue registration after review, December6. Bounded staged pilot only.',model_root=str(cp.parent.parent),checkpoint=str(cp),pinned_files=pins,tasks=N,segment_indices=ids,colors=['default','redBlock'],arms=['A','D'],gpu_seconds=8*3600,storage_bytes=8*1024**3,seed=100,search=dict(candidates=32,iterations=2,topk=5,horizon_simulator_controls=25,horizon_model_steps=5,frameskip=5,max_replans=20,execute_simulator_controls=5),scope='Original joint seed0 epoch5; adaptation OFF. Correct all scored visual times, retain predicted proprio. Reduced-search pilot, not full-budget deployment.',reference='candidate0 (CEM mean) for diagnostic B/C only; no B/C deployment',oracle='Separate environment reset to original episode seed/state, replay full executed prefix then candidate. Never reset current state from incomplete pose.',order='CPU replay gate, two actual-CEM candidate diagnostics, paired A/D closed loop; technical gates only, no success-based selection.')
 immutable(DEST/'protocol.json',p)
 import hydra
 sys.path.insert(0,str(LIVE));import custom_resolvers
 from omegaconf import OmegaConf
 configs={}
 for color in p['colors']:
  for arm in p['arms']:
   a=arguments(color,arm)
   with hydra.initialize_config_dir(config_dir=str(LIVE/'conf'),version_base='1.1'):cfg=hydra.compose(config_name=a[1],overrides=a[2:])
   configs[color+'_'+arm]=OmegaConf.to_container(cfg,resolve=True)
 immutable(DEST/'resolved_configs.json',configs)
 save(DEST/'prepared.json',dict(state='prepared',configs=4,tasks_per_cell=N,new_gpu_work=False))

def validate():
 p=read(DEST/'protocol.json')
 for f,h in p['pinned_files'].items():assert digest(f)==h,'Pinned input changed: '+f
 return p

def segments():
 d=helper()
 with d.TARGETS.open('rb') as f:b=pickle.load(f)
 return [b['segments'][i] for i in read(DEST/'protocol.json')['segment_indices']]

def make_env(color,segment):
 from env.pusht.pusht_wrapper import PushTWrapper
 e=PushTWrapper(with_velocity=True,with_target=True,**({'color':'Red'} if color=='redBlock' else {}))
 if 'shape' in segment:e.update_env({'shape':segment['shape']})
 return e

def replay(env,seed,initial,prefix,candidate,stride):
 """Return model-time observations, retaining exact episode prefix physics."""
 import numpy as np
 actions=np.concatenate([prefix,candidate],axis=0)
 obs,states=env.rollout(seed,initial,actions)
 ids=len(prefix)+np.arange(0,len(candidate)+1,stride)
 return {k:v[ids] for k,v in obs.items()},states[ids]

def cpu_gate():
 sys.path.insert(0,str(LIVE));import numpy as np
 records=[];targets={}
 for color in ('default','redBlock'):
  for i,s in enumerate(segments()):
   state=np.asarray(s['states'][0]);state=np.pad(state,(0,7-len(state)))
   a=np.asarray(s['actions'],dtype=np.float32)/100.;split=max(1,len(a)//2)
   e1=make_env(color,s);e2=make_env(color,s)
   try:
    obs,states=e1.rollout(100*i+1,state,a)
    targets[color+'_'+str(i)]=dict(initial=state.tolist(),goal=states[-1].tolist(),initial_visual_sha256=hashlib.sha256(np.ascontiguousarray(obs['visual'][0]).tobytes()).hexdigest(),goal_visual_sha256=hashlib.sha256(np.ascontiguousarray(obs['visual'][-1]).tobytes()).hexdigest())
    other,ss=replay(e2,100*i+1,state,a[:split],a[split:],1)
    assert np.array_equal(states[split:],ss)
    assert all(np.array_equal(obs[k][split:],other[k]) for k in obs)
    # Candidate queries must not change the reference environment.
    before=(e1.agent.position.x,e1.agent.position.y,e1.block.position.x,e1.block.position.y,e1.block.angle)
    replay(e2,100*i+1,state,a[:split],a[split:][::-1].copy(),1)
    after=(e1.agent.position.x,e1.agent.position.y,e1.block.position.x,e1.block.position.y,e1.block.angle)
    assert before==after
    records.append(dict(color=color,task=i,steps=len(a),block_moved=bool(np.max(np.abs(states[:,2:5]-states[0,2:5]))>1e-6),exact_state_and_pixels=True,reference_environment_unchanged=True))
   finally:e1.close();e2.close()
 assert any(x['block_moved'] for x in records),'No block-moving fixture covered'
 save(DEST/'expected_targets.json',targets)
 # Explicit stationary-block control in a separated state.
 e1=make_env('default',{});e2=make_env('default',{})
 try:
  initial=np.array([50.,50.,300.,300.,0.,0.,0.]);a=np.zeros((10,2),dtype=np.float32)
  ob,st=e1.rollout(17,initial,a);oo,ss=replay(e2,17,initial,a[:5],a[5:],1)
  assert np.array_equal(st[5:],ss) and all(np.array_equal(ob[k][5:],oo[k]) for k in ob)
  assert np.max(np.abs(st[:,2:5]-st[0,2:5]))<1e-6
 finally:e1.close();e2.close()
 save(DEST/'cpu_replay_gate.json',dict(state='passed',stationary_block_control=True,records=records,method='Independent full-prefix replays; pixel/state equality and isolation. Block movement checked; contact solver cache is regenerated by replay.'))

@contextlib.contextmanager
def preserve_rng():
 import numpy as np,torch
 py=random.getstate();npstate=np.random.get_state();cpu=torch.get_rng_state();gpu=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
 try:yield
 finally:
  random.setstate(py);np.random.set_state(npstate);torch.set_rng_state(cpu)
  if gpu is not None:torch.cuda.set_rng_state_all(gpu)

def repaired(pred,truth,arm):
 if arm=='A':return pred
 if arm=='B':return truth[:1]+pred-pred[:1]
 if arm=='C':return pred[:1]+truth-truth[:1]
 if arm=='D':return truth
 raise ValueError(arm)

class DiagnosticComplete(Exception):pass

def plan_entry(color,arm,stage):
 sys.path.insert(0,str(LIVE));import numpy as np,torch,plan
 from planning.adajepa_mpc import AdaJEPAMPCPlanner
 from planning.cem import CEMPlanner
 from einops import rearrange
 active={};chosen=segments();original_single=AdaJEPAMPCPlanner._plan_single;original_cem=CEMPlanner.plan
 # No world-model source or tensor is modified; hook only during native CEM calls.
 def single(mpc,obs_0_i,obs_g_i,env_i,seed_i,state_0_i,state_g_i):
  e=make_env(color,chosen[mpc._sample_idx]);active.update(mpc=mpc,env=e,seed=seed_i[0],initial=state_0_i[0].copy(),sample=mpc._sample_idx)
  try:return original_single(mpc,obs_0_i,obs_g_i,env_i,seed_i,state_0_i,state_g_i)
  finally:e.close();active.clear()
 AdaJEPAMPCPlanner._plan_single=single
 def cem(cem,obs_0,obs_g,actions=None,step=None):
  mpc=active['mpc'];original_rollout=cem.wm.rollout;calls=[0]
  def hooked(obs_0,act,**kw):
   pred,z=original_rollout(obs_0,act,**kw)
   if arm=='A' and stage=='deployment':return pred,z
   assert act.shape[0]==32 and obs_0['visual'].shape[1]==1
   stride=cem.evaluator.frameskip
   prefix=torch.cat(mpc.planned_actions,dim=1) if mpc.planned_actions else act[:1,:0]
   raw_prefix=cem.preprocessor.denormalize_actions(rearrange(prefix.detach().cpu(),'b t (f d) -> b (t f) d',f=stride)).numpy()[0]
   raw=cem.preprocessor.denormalize_actions(rearrange(act.detach().cpu(),'b t (f d) -> b (t f) d',f=stride)).numpy()
   truth=[];started=time.monotonic();final_states=[]
   with preserve_rng(),torch.no_grad():
    for i,a in enumerate(raw):
     ob,states=replay(active['env'],active['seed'],active['initial'],raw_prefix,a,stride)
     trans=cem.preprocessor.transform_obs({k:v[None] for k,v in ob.items()})
     trans={k:v.to(cem.device) for k,v in trans.items()}
     # Actual current visual/proprio observations must equal native MPC feedback.
     for k in ('visual','proprio'):torch.testing.assert_close(trans[k][:,:1],obs_0[k][i:i+1],rtol=0,atol=1e-6)
     zz=cem.wm.encode_obs(trans)['visual'];truth.append(zz);final_states.append(states[-1])
   truth=torch.cat(truth);assert truth.shape==pred['visual'].shape
   assert torch.isfinite(truth).all()
   # Initial observed timestep is not an intervention target.
   torch.testing.assert_close(truth[:,:1],pred['visual'][:,:1],rtol=1e-4,atol=1e-5)
   truth[:,:1]=pred['visual'][:,:1]
   if stage=='diagnostic':
    goal=cem.wm.encode_obs({k:v.to(cem.device) for k,v in cem.preprocessor.transform_obs(obs_g).items()})
    scores={a:cem.objective_fn(dict(pred,visual=repaired(pred['visual'],truth,a)),goal,step=step).detach().cpu().numpy() for a in ('A','B','C','D')}
    np.savez_compressed(Path.cwd()/'candidate_diagnostic.npz',actions=act.detach().cpu().numpy(),predicted_visual=pred['visual'].detach().cpu().numpy(),actual_visual=truth.cpu().numpy(),predicted_proprio=pred['proprio'].detach().cpu().numpy(),final_states=np.asarray(final_states),**scores)
    save(Path.cwd()/'diagnostic_complete.json',dict(state='complete',candidates=32,horizon=int(act.shape[1]),frameskip=stride,oracle_seconds=time.monotonic()-started,reference=0,selected={a:int(v.argmin()) for a,v in scores.items()},same_initial_feedback=True))
    raise DiagnosticComplete()
   calls[0]+=1
   with (Path.cwd()/'oracle_calls.jsonl').open('a') as f:f.write(json.dumps(dict(task=active['sample'],replan=mpc.iter,iteration=calls[0],seconds=time.monotonic()-started,candidates=len(raw),prefix_controls=len(raw_prefix),feedback_parity=True))+'\n')
   corrected=dict(pred,visual=truth)
   return corrected,z  # Internal recursive prediction and proprio remain untouched.
  cem.wm.rollout=hooked
  try:return original_cem(cem,obs_0,obs_g,actions=actions,step=step)
  finally:cem.wm.rollout=original_rollout
 CEMPlanner.plan=cem
 original_perform=plan.PlanWorkspace.perform_planning
 original_eval=plan.PlanEvaluator.eval_actions
 def capture(evaluator,actions,action_len=None,filename='output',save_video=False):
  result=original_eval(evaluator,actions,action_len,filename,save_video)
  if filename=='output_final':
   logs,success,obs,states=result
   np.savez_compressed(Path.cwd()/'physical_trajectories.npz',states=states,success=success,state_0=evaluator.state_0,state_g=evaluator.state_g,actions=actions.detach().cpu().numpy(),action_len=action_len)
  return result
 plan.PlanEvaluator.eval_actions=capture
 def perform(workspace):
  expected=read(DEST/'expected_targets.json')
  for i in range(N):
   e=expected[color+'_'+str(i)]
   np.testing.assert_array_equal(workspace.state_0[i],e['initial']);np.testing.assert_array_equal(workspace.state_g[i],e['goal'])
   for ob,key in [(workspace.obs_0,'initial_visual_sha256'),(workspace.obs_g,'goal_visual_sha256')]:assert hashlib.sha256(np.ascontiguousarray(ob['visual'][i,0]).tobytes()).hexdigest()==e[key]
  save(Path.cwd()/'targets_verified.json',dict(state='passed',tasks=N,source_sha256=digest(DEST/'expected_targets.json')))
  def whash():
   h=hashlib.sha256()
   for k,v in workspace.wm.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
   return h.hexdigest()
  before=whash()
  try:result=original_perform(workspace)
  except DiagnosticComplete:
   assert whash()==before
   save(Path.cwd()/'weights_unchanged.json',dict(state='passed',sha256=before));return None
  assert whash()==before
  save(Path.cwd()/'weights_unchanged.json',dict(state='passed',sha256=before));return result
 plan.PlanWorkspace.perform_planning=perform
 sys.argv=[str(LIVE/'plan.py'),'--config-path',str(LIVE/'conf')]+arguments(color,arm,stage)
 if os.environ.get('ORACLE_CONFIG_ONLY')=='1':sys.argv+=['--cfg','job','--resolve']
 plan.main()

def terminal(out):
 rows=[json.loads(x) for x in (out/'per_iter_logs.json').read_text().splitlines() if x.strip()];latest={}
 for r in rows:
  i=r['sample_idx'];prev=latest.get(i);assert type(r['success']) is bool and r['step']==(prev['step']+1 if prev else 1)
  assert not prev or not prev['success'];assert 1<=r['step']<=20;latest[i]=r
 assert sorted(latest)==list(range(N));assert all(r['success'] or r['step']==20 for r in latest.values())
 logs=[json.loads(x) for x in (out/'logs.json').read_text().splitlines() if x.strip()];final=[x for x in logs if 'final_eval/success_rate' in x]
 wins=sum(r['success'] for r in latest.values());assert final and abs(final[-1]['final_eval/success_rate']-wins/N)<1e-6
 assert read(out/'weights_unchanged.json')['state']=='passed'
 assert read(out/'targets_verified.json')['state']=='passed'
 import numpy as np
 with np.load(out/'physical_trajectories.npz') as data:
  assert data['states'].shape[0]==N and np.isfinite(data['states']).all()
  assert data['success'].shape==(N,) and np.array_equal(data['success'],[latest[i]['success'] for i in range(N)])
 return wins

def pipeline():
 assert os.environ.get('ORACLE_SUPERVISOR_PID')==str(os.getppid())
 validate();assert read(DEST/'cpu_replay_gate.json')['state']=='passed'
 for stage in ('diagnostic','deployment'):
  for color in ('default','redBlock'):
   for arm in (('D',) if stage=='diagnostic' else ('A','D')):
    out=DEST/stage/(color+'_'+arm);assert not out.exists();out.mkdir(parents=True)
    save(DEST/'progress.json',dict(stage=stage,color=color,arm=arm))
    with (out/'eval.log').open('w') as f:subprocess.run([PYTHON,str(DEST/'runner.py'),'plan','--color',color,'--arm',arm,'--stage',stage],cwd=LIVE,stdout=f,stderr=subprocess.STDOUT,check=True)
    if stage=='diagnostic':assert read(out/'diagnostic_complete.json')['state']=='complete'
    else:save(out/'complete.json',dict(state='complete',tasks=N,successes=terminal(out),color=color,arm=arm))
 validate();save(DEST/'pipeline_complete.json',dict(state='complete',cells=4,tasks=32))

def run():
 s=read(QUEUE/'jobs'/JOB/'status.json');assert os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1' and s['state']=='running' and s['pid']==os.getppid() and str(s['gpu'])==os.environ.get('CUDA_VISIBLE_DEVICES')
 p=validate()
 with (DEST/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);assert not (DEST/'execution.json').exists(),'Preserve previous attempt'
  save(DEST/'execution.json',dict(started=time.time(),gpu=s['gpu'],budget_seconds=p['gpu_seconds']))
  start=time.monotonic();child=subprocess.Popen([PYTHON,str(DEST/'runner.py'),'pipeline'],cwd=LIVE,start_new_session=True,env=dict(os.environ,ORACLE_SUPERVISOR_PID=str(os.getpid())));reason=None
  try:
   while child.poll() is None:
    elapsed=time.monotonic()-start;size=sum(f.stat().st_size for f in DEST.rglob('*') if f.is_file())
    save(DEST/'budget_ledger.json',dict(seconds=elapsed,bytes=size))
    if elapsed>=p['gpu_seconds']-20 or size>=p['storage_bytes']-1024**3:reason='budget_limit';break
    time.sleep(2)
  finally:
   if child.poll() is None:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  save(DEST/'execution_result.json',dict(exit_code=child.returncode,reason=reason,seconds=time.monotonic()-start))
  assert child.returncode==0 and reason is None,'Partial work retained; do not auto-retry'
  assert read(DEST/'pipeline_complete.json')['state']=='complete'
  save(DEST/'complete.json',dict(state='complete',cells=4,tasks=32))

def register():
 p=validate();assert read(DEST/'cpu_replay_gate.json')['state']=='passed';assert read(DEST/'entrypoint_gate.json')['state']=='passed'
 jobs=[dict(id=JOB,family='fresh',priority=11000,command=[PYTHON,'-u',str(DEST/'runner.py'),'run'],cwd=str(LIVE),completion=str(DEST/'complete.json'),completion_kind='json_complete',env={'ADAJEPA_QUEUE_OWNS_GPU':'1','DATASET_DIR':'/home/jinwoo/adajepa-experiments/data_full','SDL_VIDEODRIVER':'dummy'},depends=[],authorization=p['authorization'])]
 immutable(QUEUE/'oracle_visual_pilot_jobs.json',jobs)
 save(DEST/'registration.json',dict(state='queued',jobs=jobs,existing_jobs_changed=False))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('mode',choices=['prepare','cpu-gate','plan','pipeline','run','register']);a.add_argument('--public',default='/home/jinwoo/adajepa-paper-b');a.add_argument('--color',choices=['default','redBlock']);a.add_argument('--arm',choices=['A','D']);a.add_argument('--stage',choices=['diagnostic','deployment'],default='deployment');v=a.parse_args()
 if v.mode=='prepare':prepare(v.public)
 elif v.mode=='cpu-gate':cpu_gate()
 elif v.mode=='plan':plan_entry(v.color,v.arm,v.stage)
 elif v.mode=='pipeline':pipeline()
 elif v.mode=='run':run()
 else:register()
