"""Authorized matched S7/C7 data-efficiency study; exclusive bounded queue job.
Immutable private runner, cached frozen inputs, predictor-only fits and OFF CEM.
"""
import argparse, hashlib, json, os, signal, subprocess, sys, time, shutil, fcntl
from pathlib import Path
LIVE=Path('/home/jinwoo/adajepa-two-track')
ROOT=LIVE/'two_track_outputs/seed0_a5500/factorial16'
DEST=ROOT/'matched_fresh_predictor_20261206'
QUEUE=Path('/home/jinwoo/adajepa-visual-robustness/long_training_20261202')
PYTHON='/home/jinwoo/.venvs/adajepa/bin/python'
JOB='matched_fresh_s7_c7_data_efficiency_20261206'
STEPS=(0,100,300,1000,3000,10000)
COLORS=('default','blue','green')

def read(p): return json.loads(Path(p).read_text())
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for a in iter(lambda:f.read(8*1024*1024),b''):h.update(a)
 return h.hexdigest()
def immutable(p,x):
 if Path(p).exists():assert read(p)==x, str(p)
 else:save(p,x)
def imports():
 sys.path.insert(0,str(LIVE));sys.path.insert(0,str(DEST/'helpers'))
 import torch
 torch.set_num_threads(2)
 import scripts.frozen_predictor_study as legacy
 return legacy

def sample(rng,n):
 # Shared schedule, independent of initialization/dropout; same input/target color.
 return rng.integers(n,size=32),rng.integers(3,size=32)
def fits():
 return [(e,m,s,n) for n in (8192,1024,4096) for e in ('S7','C7') for m in ('direct','residual') for s in (0,1,2)]
def name(cell):return '%s_%s_seed%d_n%d'%cell

def prepare(public):
 public=Path(public);audit=read(public/'docs/research/matched_fresh_predictor_design_2026-12-06/audit.json')
 DEST.mkdir(parents=True,exist_ok=True);(DEST/'helpers').mkdir(exist_ok=True)
 sources={'runner.py':Path(__file__),'helpers/fresh_predictor_compatibility.py':public/'scripts/fresh_predictor_compatibility.py','helpers/pusht_deployment_seeds.py':public/'scripts/pusht_deployment_seeds.py'}
 for rel,p in sources.items():
  target=DEST/rel
  if target.exists():assert digest(target)==digest(p)
  else:shutil.copyfile(p,target)
 pinned={str(DEST/rel):digest(DEST/rel) for rel in sources}
 for folder in ('models','planning','env','datasets','conf'):
  for p in (LIVE/folder).rglob('*'):
   if p.suffix in ('.py','.yaml'):pinned[str(p)]=digest(p)
 for rel in ('plan.py','evaluator.py','preprocessor.py','utils.py','scripts/frozen_predictor_study.py','scripts/factorial16.py','scripts/transition_geometry/counterfactual.py'):
  p=LIVE/rel
  if p.exists():pinned[str(p)]=digest(p)
 for e in ('S7','C7'):
  cp=Path(audit['encoder_checkpoints'][e]['path']);assert digest(cp)==audit['encoder_checkpoints'][e]['sha256']
  pinned[str(cp)]=digest(cp);pinned[str(cp.parent.parent/'hydra.yaml')]=digest(cp.parent.parent/'hydra.yaml')
 source=Path(audit['shared_reference']['path']);pinned[str(source)]=digest(source);assert pinned[str(source)]==audit['shared_reference']['sha256']
 legacy=ROOT/'frozen_predictor_2x2_20261202';manifest=read(legacy/'cache_manifest.json')
 pinned[str(legacy/'cache_manifest.json')]=digest(legacy/'cache_manifest.json')
 for p,h in manifest['files'].items():
  if Path(p).name.startswith('C7_'):assert digest(p)==h;pinned[p]=h
 for h in (1,3):
  bank=ROOT/f'transition_geometry_followup/20261201_v2/full_h{h}/bank'
  assert read(bank/'contract.json')['version']=='live-shape-color-v2'
  assert len(list(bank.glob('start_*.npz')))==15
  for p in bank.iterdir():
   if p.suffix in ('.npz','.json'):pinned[str(p)]=digest(p)
 target=Path('/home/jinwoo/adajepa-experiments/data/pushobj_eval/val_T/plan_targets.pkl');pinned[str(target)]=digest(target)
 refs=read(public/'docs/research/matched_fresh_predictor_design_2026-12-06/joint_off_reference_audit.json')
 assert len({r['physical_target_hash'] for r in refs})==1
 protocol=dict(version='matched-same-color-fresh-v1',authorization='User approved data-efficiency-inclusive scope on December6:36 fits,24 OFF cells,16 exclusive GPU-hours,40GiB. No new encoder training.',gpu_seconds=16*3600,storage_bytes=40*1024**3,fit_cells=[dict(id=name(c),encoder=c[0],mode=c[1],seed=c[2],n=c[3]) for c in fits()],steps=list(STEPS),schedule_seed=20261206,encoders={e:audit['encoder_checkpoints'][e] for e in ('S7','C7')},reference=audit['shared_reference'],pinned_files=pinned,legacy_cache=str(legacy),physical_target_hash=refs[0]['physical_target_hash'],deployment_cells=24,order='All36 prediction/action-response fits; then24 full-data OFF deployments. Existing queue jobs retain precedence.',readout='Fixed full8192-window TRAIN/default ridge diagnostic, shared across data budgets; not a small-data end-to-end estimator.')
 # Resolve all24 deployment overrides on CPU before queue registration.
 sys.path.insert(0,str(DEST/'helpers'));sys.path.insert(0,str(LIVE))
 import hydra
 from omegaconf import OmegaConf
 configs={}
 for cell in fits():
  if cell[3]!=8192:continue
  for color in ('default','redBlock'):
   args=deployment_arguments(DEST/'packages'/name(cell),color,DEST/'deployment'/name(cell)/color)
   with hydra.initialize_config_dir(config_dir=str(LIVE/'conf'),version_base='1.1'):
    cfg=hydra.compose(config_name='adajepa_plan_cem_pushobj',overrides=args[5:])
   assert cfg.planner.adapt.steps==0 and cfg.planner.adapt.lr==0 and cfg.num_start_frames==1
   assert cfg.model_epoch=='fresh10000' and cfg.planner.sub_planner.num_samples==200
   configs[name(cell)+'_'+color]=OmegaConf.to_container(cfg,resolve=True)
 immutable(DEST/'resolved_deployment_configs.json',configs)
 protocol['pinned_files'][str(DEST/'resolved_deployment_configs.json')]=digest(DEST/'resolved_deployment_configs.json')
 immutable(DEST/'protocol.json',protocol)
 immutable(DEST/'authorization.json',dict(date='2026-12-06',scope=protocol['authorization'],user_confirmation='그러면 그렇게 해보자'))
 print('Prepared',len(protocol['fit_cells']),'fits; not registered')

def validate():
 p=read(DEST/'protocol.json')
 for f,h in p['pinned_files'].items():assert digest(f)==h,'Pinned input changed: '+f
 return p

def world(encoder):
 l=imports();import torch
 from omegaconf import OmegaConf
 from plan import load_model
 p=read(DEST/'protocol.json');cp=Path(p['encoders'][encoder]['path']);cfg=OmegaConf.load(cp.parent.parent/'hydra.yaml')
 wm=load_model(cp,cfg,1,'cuda:0').eval();common=torch.load(p['reference']['path'],map_location='cpu',weights_only=False)
 wm.action_encoder=common['action_encoder'].cuda().eval();wm.proprio_encoder=common['proprio_encoder'].cuda().eval();wm.requires_grad_(False)
 assert l.state_hash(wm.action_encoder)==p['reference']['module_hashes']['action'] and l.state_hash(wm.proprio_encoder)==p['reference']['module_hashes']['proprio']
 return wm,cfg

def cache():
 l=imports();import numpy as np,torch,hydra,gc
 from torch.utils.data import DataLoader
 from datasets.pusht_dset import FixedColorPushTDataset
 out=DEST/'cache';out.mkdir(exist_ok=True);manifest={}
 for e in ('C7','S7'):
  wm,cfg=world(e);before=l.state_hash(wm.encoder)
  for split,colors in [('train',COLORS),('val',COLORS+('redBlock',))]:
   for color in colors:
    dst=out/f'{e}_{split}_{color}.npz';ref=l.DEST/'cache'/f'C7_{split}_{color}.npz'
    if e=='C7':
     if not dst.exists():dst.symlink_to(ref)
    elif not dst.exists():
     with np.load(ref) as a:items=a['pairs'].tolist()
     ds=FixedColorPushTDataset(data_path=str(l.DATA/split),color_domain=color,transform=hydra.utils.instantiate(cfg.env.dataset.transform));zs=[];states=[];actions=[]
     with torch.no_grad():
      for obs,act,state in DataLoader(l.Windows(ds,items),batch_size=32,num_workers=2):
       z=wm.encode({k:v.cuda() for k,v in obs.items()},act.cuda())[:,:,0]
       assert z.shape[1:]==(4,404) and torch.isfinite(z).all()
       zs.append(z.cpu().numpy());states.append(state.numpy());actions.append(act.numpy())
     tmp=dst.with_suffix('.partial.npz');np.savez(tmp,z=np.concatenate(zs),states=np.concatenate(states),actions=np.concatenate(actions),pairs=items);tmp.replace(dst);del ds,zs;gc.collect()
    with np.load(dst) as a,np.load(ref) as b:
     for k in ('pairs','states','actions'):assert np.array_equal(a[k],b[k])
     assert np.array_equal(a['z'][...,384:],b['z'][...,384:])
    manifest[str(dst)]=digest(dst);print('Cache',e,split,color,flush=True)
  a=dict(np.load(out/f'{e}_train_default.npz'));x=a['z'][:,3,:384].astype(float);s=a['states'][:,3];y=np.c_[s[:,:4],np.sin(s[:,4]),np.cos(s[:,4])];mu=x.mean(0);scale=max(float(np.sqrt(np.mean((x-mu)**2))),1e-6);xx=(x-mu)/scale;bias=y.mean(0);coef=np.linalg.solve(xx.T@xx+np.eye(384),xx.T@(y-bias))
  np.savez(out/f'{e}_physical_probe.npz',mean=mu,scale=scale,bias=bias,coef=coef)
  assert l.state_hash(wm.encoder)==before
  candidate_cache(e,wm,cfg)
  del wm;gc.collect();torch.cuda.empty_cache()
 order=np.random.default_rng(20261206).permutation(8192);save(out/'nested_rows.json',{str(n):order[:n].tolist() for n in (1024,4096,8192)})
 save(out/'manifest.json',dict(files=manifest,frozen_modules_verified=True,protocol_sha256=digest(DEST/'protocol.json')))


def candidate_cache(e,wm,cfg):
 import numpy as np,torch,hydra
 from datasets.pusht_dset import ACTION_MEAN,ACTION_STD
 from scripts.transition_geometry.counterfactual import tensor_obs
 out=DEST/'candidate_cache';out.mkdir(exist_ok=True);transform=hydra.utils.instantiate(cfg.env.dataset.transform)
 with torch.no_grad():
  for h in (1,3):
   bank=ROOT/f'transition_geometry_followup/20261201_v2/full_h{h}/bank'
   for path in sorted(bank.glob('start_*.npz')):
    b=dict(np.load(path));n=len(b['actions']);assert n==32
    for ci,color in enumerate(('default','redBlock')):
     dst=out/f'{e}_h{h}_{path.stem}_{color}.npz'
     if dst.exists():continue
     obs={k:v.cuda() for k,v in tensor_obs(b['history'][:,:,ci],b['history_states'],transform).items()}
     a=np.concatenate([np.broadcast_to(b['history_actions'],(n,2,10)),b['actions'].reshape(n,h,10)],axis=1)
     aa=((torch.tensor(a,dtype=torch.float32).reshape(n,-1,2)-ACTION_MEAN)/ACTION_STD).reshape(n,-1,10).cuda()
     z=wm.encode(obs,aa[:,:3])[:,:,0];act=wm.encode_act(aa)
     future={k:v.cuda() for k,v in tensor_obs(b['future'][:,ci,None],b['end'][:,None],transform).items()};y=wm.encode(future,torch.zeros(n,1,10,device='cuda'))[:,0,0,:394]
     # Validate cached autoregression against the native world-model implementation.
     _,native=wm.rollout(obs,aa);p=rollout(wm.predictor,z,act,h,wm.forward_mode)
     assert torch.allclose(p,native[:,-1,0,:394],atol=1e-5,rtol=1e-5)
     goal={k:v.cuda() for k,v in tensor_obs(b['goal_image'][ci][None,None],b['goal_state'][None,None],transform).items()};g=wm.encode(goal,torch.zeros(1,1,10,device='cuda'))[0,0,0,:394]
     np.savez_compressed(dst,z=z.cpu().numpy(),action_embeddings=act.cpu().numpy(),y=y.cpu().numpy(),goal=g.cpu().numpy(),end=b['end'],goal_state=b['goal_state'],contact=b['contact'],bank_sha256=digest(path))

def rollout(net,z,act,h,mode):
 from scripts.frozen_predictor_study import predictor_output
 import torch
 for k in range(h):
  p=predictor_output(net,z[:,-3:],mode)[:,-1,:394]
  if k<h-1:z=torch.cat([z,torch.cat([p,act[:,3+k]],-1)[:,None]],1)
 return p

def response_metrics(pred,target):
 import numpy as np
 u=target-target.mean(0);v=pred-pred.mean(0);den=float((u*u).sum());pv=float((v*v).sum());norm=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1);valid=norm>1e-12
 return dict(response_error_energy=float(((v-u)**2).sum()),observed_response_energy=den,predicted_response_energy=pv,response_nse=float(((v-u)**2).sum()/den) if den>1e-12 else None,amplitude_ratio=float(np.sqrt(pv/den)) if den>1e-12 else None,response_cosine=float(np.mean((u*v).sum(1)[valid]/norm[valid])) if valid.any() else None,defined_cosines=int(valid.sum()),shuffle_expected_nse=1+pv/den if den>1e-12 else None,zero_response_nse=1 if den>1e-12 else None,magnitude_rmse=float(np.sqrt(np.mean((np.linalg.norm(u,axis=1)-np.linalg.norm(v,axis=1))**2))),centroid_mse=float(np.mean((pred.mean(0)-target.mean(0))**2)),endpoint_mse=float(np.mean((pred-target)**2)))

def native_endpoint_cost(pred,goal):
 import torch,numpy as np
 from planning.objectives import create_objective_fn
 def obs(x):
  t=torch.tensor(x);return dict(visual=t[:,None,None,:384],proprio=t[:,None,384:394])
 return create_objective_fn(1,2,'staged')(obs(pred),obs(np.broadcast_to(goal,pred.shape).copy()),step=0).numpy()


def evaluate_candidates(net,cell,step,probe):
 import numpy as np,torch
 from planning.objectives import create_objective_fn
 e,mode,seed,n=cell;net.eval();rows=[];out=DEST/'fits'/name(cell)/'candidate_predictions';out.mkdir(exist_ok=True)
 with torch.no_grad():
  for path in sorted((DEST/'candidate_cache').glob(e+'_*.npz')):
   a=dict(np.load(path));h=int(path.name.split('_')[1][1:]);z=torch.tensor(a['z'],device='cuda');act=torch.tensor(a['action_embeddings'],device='cuda');p=rollout(net,z,act,h,mode).float().cpu().numpy();y=a['y']
   assert np.isfinite(p).all();r=dict(cache=path.name,step=step,horizon=h,**response_metrics(p[:,:384],y[:,:384]))
   mu,sc,bias,coef=[probe[k] for k in ('mean','scale','bias','coef')];decoded=(p[:,:384]-mu)/sc@coef+bias;actual=(y[:,:384]-mu)/sc@coef+bias
   for label,d in [('predicted',decoded),('observed',actual)]:
    for part,sl in [('agent',slice(0,2)),('block',slice(2,4))]:
     err=d[:,sl]-a['end'][:,sl];relative=err-err.mean(0)
     r[label+'_'+part+'_endpoint_rmse']=float(np.sqrt((err**2).sum(1).mean()));r[label+'_'+part+'_response_rmse']=float(np.sqrt((relative**2).sum(1).mean()))
    da=np.arctan2(d[:,4],d[:,5])-a['end'][:,4];r[label+'_angle_mae_rad']=float(np.abs(np.arctan2(np.sin(da),np.cos(da))).mean())
   cost=native_endpoint_cost(p,a['goal'])
   da=a['end'][:,4]-a['goal_state'][4];true=((a['end'][:,:4]-a['goal_state'][:4])**2).sum(1)/400+(np.arctan2(np.sin(da),np.cos(da))/(np.pi/9))**2
   eligible=np.arange(1 if h==3 else 0,32);selected=int(eligible[np.argmin(cost[eligible])]);r.update(selected=selected,physical_regret=float(true[selected]-true[eligible].min()),ranking_candidates=len(eligible))
   np.savez_compressed(out/f'step{step}_{path.name}',predicted=p,decoded_predicted=decoded,decoded_observed=actual,native_cost=cost,physical_cost=true)
   rows.append(r)
 save(out/f'metrics_step{step}.json',rows);net.train()


def train(cell):
 l=imports();import numpy as np,torch
 from omegaconf import OmegaConf
 e,mode,seed,n=cell;run=DEST/'fits'/name(cell);run.mkdir(parents=True,exist_ok=True)
 cfg=OmegaConf.load(Path(read(DEST/'protocol.json')['encoders'][e]['path']).parent.parent/'hydra.yaml');net=l.fresh(cfg,seed,'cuda');initial=l.state_hash(net)
 rows=np.array(read(DEST/'cache/nested_rows.json')[str(n)]);data=torch.tensor(np.stack([np.load(DEST/'cache'/f'{e}_train_{c}.npz')['z'][rows] for c in COLORS]),device='cuda')
 vals={}
 for c in COLORS+('redBlock',):
  a=dict(np.load(DEST/'cache'/f'{e}_val_{c}.npz'));a['tensor']=torch.tensor(a['z'],device='cuda');vals[c]=a
 probe=dict(np.load(DEST/'cache'/f'{e}_physical_probe.npz'));opt=torch.optim.AdamW(net.parameters(),lr=5e-4,weight_decay=.01);rng=np.random.default_rng(20261206);metrics=[];start=time.monotonic();sample_digest=hashlib.sha256()
 protocol=dict(encoder=e,mode=mode,seed=seed,n=n,steps=10000,initial_predictor_hash=initial,protocol_sha256=digest(DEST/'protocol.json'),nested_rows_sha256=digest(DEST/'cache/nested_rows.json'),cached_inputs_only=True)
 if (run/'checkpoint_latest.pt').exists():raise RuntimeError('Partial fit preserved; no automatic restart')
 save(run/'protocol.json',protocol)
 for step in range(10001):
  if step:
   idx,col=sample(rng,n);sample_digest.update(np.stack([idx,col]).tobytes());ix=torch.tensor(idx,device='cuda');cc=torch.tensor(col,device='cuda');x=data[cc,ix,:3];y=data[cc,ix,1:,:394];opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16):p=l.predictor_output(net,x,mode)[...,:394];loss=((p.float()-y.float())**2).mean()
   assert torch.isfinite(loss);loss.backward()
   if step<=100:assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
   opt.step()
  if step in STEPS:
   # Preserve dropout RNG so evaluation cannot change the training trajectory.
   cpu_rng=torch.get_rng_state();gpu_rng=torch.cuda.get_rng_state()
   new=l.evaluate(net,mode,vals,probe,'cuda',step)
   for r in new:
    a=vals[r['color']]['z'];r['copy_visual_mse']=float(np.mean((a[:,3,:384]-a[:,2,:384])**2));r['target_visual_variance']=float(np.var(a[:,3,:384],axis=0).mean());r['precision']='CUDA bf16; candidate autoregression float32'
   metrics+=new;save(run/'metrics.json',metrics)
   evaluate_candidates(net,cell,step,probe)
   torch.set_rng_state(cpu_rng);torch.cuda.set_rng_state(gpu_rng)
   payload=dict(predictor=net.state_dict(),step=step,protocol=protocol)
   torch.save(payload,run/f'predictor_step{step}.pt')
   torch.save(dict(**payload,optimizer=opt.state_dict(),numpy_rng=rng.bit_generator.state,torch_rng=cpu_rng,cuda_rng=gpu_rng),run/'checkpoint.tmp');(run/'checkpoint.tmp').replace(run/'checkpoint_latest.pt')
   if step==100:
    peak=torch.cuda.max_memory_allocated();assert peak<20*1024**3
    save(run/'pilot_gate.json',dict(state='passed',finite_first100_gradients=True,optimizer_scope='predictor only; cached frozen modules',seconds_including_evaluation=time.monotonic()-start,peak_memory_bytes=peak))
  if step%100==0:save(run/'status.json',dict(state='training',step=step,elapsed_seconds=time.monotonic()-start));print(name(cell),step,flush=True)
 save(run/'complete.json',dict(state='complete',steps=10000,checkpoint_sha256=digest(run/'predictor_step10000.pt'),schedule_digest=sample_digest.hexdigest(),initial_predictor_hash=initial,elapsed_seconds=time.monotonic()-start))


def export(cell):
 import torch
 from omegaconf import OmegaConf
 from fresh_predictor_compatibility import assemble
 e,mode,seed,n=cell;p=read(DEST/'protocol.json');cp=Path(p['encoders'][e]['path']);run=DEST/'fits'/name(cell);package=DEST/'packages'/name(cell);(package/'checkpoints').mkdir(parents=True,exist_ok=True)
 wm,cfg,_,components=assemble(cp,p['reference']['path'],run/'predictor_step10000.pt',OmegaConf.load(cp.parent.parent/'hydra.yaml'))
 OmegaConf.save(cfg,package/'hydra.yaml');torch.save(dict(**{k:v for k,v in components.items() if v is not None},epoch=5,encoder_epoch=5,predictor_step=10000,artifact_kind='matched_same_color_fresh'),package/'checkpoints/model_fresh10000.pth')
 return package

def deployment_arguments(package,color,out):
 import pusht_deployment_seeds as d
 args=d.command(package,color,100,out)
 args=[{'model_epoch=5':'model_epoch=fresh10000','planner.adapt.steps=1':'planner.adapt.steps=0','planner.adapt.lr=0.0005':'planner.adapt.lr=0'}.get(x,x) for x in args]
 args[1:2]=[str(DEST/'runner.py'),'plan']
 return args


def deploy(cell,color):
 import pusht_deployment_seeds as d
 package=DEST/'packages'/name(cell)
 if not package.exists():export(cell)
 out=DEST/'deployment'/name(cell)/color;out.mkdir(parents=True,exist_ok=True)
 if list(out.iterdir()):raise RuntimeError('Prior deployment output preserved')
 args=deployment_arguments(package,color,out)
 save(out/'command.json',args)
 with (out/'eval.log').open('w') as log:subprocess.run(args,cwd=LIVE,check=True,stdout=log,stderr=subprocess.STDOUT)
 outcomes=d.terminal_outcomes(out);assert d.physical_targets(out/'plan_targets.pkl')==read(DEST/'protocol.json')['physical_target_hash']
 assert read(out/'weights_unchanged.json')['state']=='passed'
 save(out/'complete.json',dict(state='complete',successes=sum(outcomes.values()),tasks=50,fit=name(cell),color=color,adaptation_steps=0,checkpoint_sha256=digest(package/'checkpoints/model_fresh10000.pth')))

def plan_entry():
 l=imports();import plan, numpy as np
 original=plan.PlanWorkspace.perform_planning
 def checked(self):
  before=l.state_hash(self.wm);result=original(self);assert l.state_hash(self.wm)==before
  save(Path.cwd()/'weights_unchanged.json',dict(state='passed',hash=before));return result
 plan.PlanWorkspace.perform_planning=checked
 original_eval=plan.PlanEvaluator.eval_actions
 def capture(self,actions,action_len=None,filename='output',save_video=False):
  result=original_eval(self,actions,action_len,filename,save_video)
  if filename=='output_final':
   logs,success,obs,states=result
   np.savez_compressed('physical_trajectories.npz',actions=actions.detach().cpu().numpy(),action_len=action_len,states=states,success=success,state_0=self.state_0,state_g=self.state_g)
  return result
 plan.PlanEvaluator.eval_actions=capture
 sys.argv=[str(LIVE/'plan.py'),'--config-path',str(LIVE/'conf')]+sys.argv[2:];plan.main()

def pipeline():
 assert os.environ.get('MATCHED_SUPERVISOR_PID')==str(os.getppid()),'Bounded supervisor required'
 imports();cache()
 for c in fits():
  save(DEST/'progress.json',dict(stage='training',fit=name(c)));train(c)
 # Check paired initialization and schedule identities before any deployment.
 manifests={c:read(DEST/'fits'/name(c)/'complete.json') for c in fits()}
 for seed in (0,1,2):assert len({r['initial_predictor_hash'] for c,r in manifests.items() if c[2]==seed})==1
 for n in (1024,4096,8192):assert len({r['schedule_digest'] for c,r in manifests.items() if c[3]==n})==1
 for c in fits():
  if c[3]!=8192:continue
  for color in ('default','redBlock'):
   save(DEST/'progress.json',dict(stage='deployment',fit=name(c),color=color));deploy(c,color)

 for f,h in read(DEST/'cache/manifest.json')['files'].items():assert digest(f)==h,'Frozen cache changed'
 validate();save(DEST/'pipeline_complete.json',dict(state='complete',fits=36,deployment_cells=24))

def disk_bytes(root):
 return sum(p.stat().st_size for p in Path(root).rglob('*') if p.is_file() and not p.is_symlink())
def budget_reason(elapsed,size,seconds,limit):
 if elapsed>=seconds-20:return 'gpu_time_ceiling'
 if size>=limit-1024**3:return 'storage_guard_margin'
 return None

def run():
 if os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')!='1':raise RuntimeError('Exclusive queue admission required')
 state=read(QUEUE/'jobs'/JOB/'status.json');assert state['state']=='running' and state['pid']==os.getppid() and str(state['gpu'])==os.environ.get('CUDA_VISIBLE_DEVICES')
 p=validate()
 with (DEST/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (DEST/'execution.json').exists():raise RuntimeError('Previous execution preserved; inspect before retry')
  started=time.monotonic();save(DEST/'execution.json',dict(started=time.time(),gpu=state['gpu'],budget_seconds=p['gpu_seconds'],storage_bytes=p['storage_bytes']))
  child=subprocess.Popen([PYTHON,'-u',str(DEST/'runner.py'),'pipeline'],cwd=LIVE,start_new_session=True,env=dict(os.environ,MATCHED_SUPERVISOR_PID=str(os.getpid())))
  reason=None
  try:
   while child.poll() is None:
    elapsed=time.monotonic()-started;size=disk_bytes(DEST);save(DEST/'budget_ledger.json',dict(elapsed_gpu_seconds=elapsed,storage_bytes=size,limit_gpu_seconds=p['gpu_seconds'],limit_storage_bytes=p['storage_bytes']))
    reason=budget_reason(elapsed,size,p['gpu_seconds'],p['storage_bytes'])
    if reason:break
    time.sleep(2)
  finally:
   if child.poll() is None:
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  save(DEST/'execution_result.json',dict(exit_code=child.returncode,stop_reason=reason,elapsed_gpu_seconds=time.monotonic()-started))
  assert child.returncode==0 and reason is None,'Study stopped; partial artifacts preserved'
  assert read(DEST/'pipeline_complete.json')['state']=='complete'
  save(DEST/'complete.json',dict(state='complete',fits=36,deployment_cells=24,elapsed_gpu_seconds=time.monotonic()-started))

def register():
 validate()
 job=dict(id=JOB,family='fresh',kind='bounded_training_and_deployment',priority=10000,command=[PYTHON,'-u',str(DEST/'runner.py'),'run'],cwd=str(LIVE),completion=str(DEST/'complete.json'),completion_kind='json_complete',env={'ADAJEPA_QUEUE_OWNS_GPU':'1','DATASET_DIR':'/home/jinwoo/adajepa-experiments/data_full'},depends=[],authorization=read(DEST/'protocol.json')['authorization'])
 immutable(QUEUE/'matched_fresh_predictor_jobs.json',[job]);print('Registered one serial bounded study,36 fits/24 OFF cells; no existing priorities changed')

if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='plan':plan_entry()
 else:
  a=argparse.ArgumentParser();a.add_argument('task',choices=['prepare','register','run','pipeline']);a.add_argument('--public-root',default='/home/jinwoo/adajepa-paper-b');args=a.parse_args()
  if args.task=='prepare':prepare(args.public_root)
  elif args.task=='register':register()
  elif args.task=='run':run()
  else:pipeline()
