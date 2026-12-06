"""CPU-only audit of frozen study checkpoints and native world-model/CEM interfaces.
No training, simulator rollout, GPU admission or queue registration.
"""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json,time,copy,tempfile,statistics
LIVE=Path('/home/jinwoo/adajepa-two-track');sys.path.insert(0,str(LIVE))
import numpy as np,torch,hydra
from omegaconf import OmegaConf
from scripts.frozen_predictor_study import DEST,OUT,SOURCE,fresh,predictor_output,state_hash,sha256
from plan import load_model,DummyWandbRun
from planning.cem import CEMPlanner
from planning.objectives import create_objective_fn
ROOT=Path(__file__).resolve().parents[1];PUB=ROOT/'docs/research/matched_fresh_predictor_design_2026-12-06'
PRIVATE=OUT/'matched_fresh_predictor_preparation_20261206'

def assemble(encoder_checkpoint,reference_checkpoint,predictor_checkpoint,config):
 cfg=OmegaConf.create(OmegaConf.to_container(config,resolve=False));p=torch.load(predictor_checkpoint,map_location='cpu',weights_only=False)
 mode=p['protocol']['mode'];cfg.model.forward_mode=mode
 source=torch.load(encoder_checkpoint,map_location='cpu',weights_only=False);reference=torch.load(reference_checkpoint,map_location='cpu',weights_only=False)
 net=fresh(cfg,p['protocol']['seed'],'cpu');net.load_state_dict(p['predictor'],strict=True);net.eval()
 components=dict(encoder=source['encoder'],proprio_encoder=reference['proprio_encoder'],action_encoder=reference['action_encoder'],predictor=net,decoder=None)
 wm=hydra.utils.instantiate(cfg.model,**components,proprio_dim=cfg.proprio_emb_dim,action_dim=cfg.action_emb_dim,concat_dim=cfg.concat_dim,num_action_repeat=cfg.num_action_repeat,num_proprio_repeat=cfg.num_proprio_repeat).eval()
 wm.requires_grad_(False)
 assert wm.action_dim==10 and wm.proprio_dim==10 and wm.concat_dim==1
 return wm,cfg,p,components

def main():
 started=time.time();torch.set_num_threads(2);torch.manual_seed(20261206);PUB.mkdir(exist_ok=True,parents=True);PRIVATE.mkdir(exist_ok=True)
 manifest=json.loads((DEST/'cache_manifest.json').read_text());assert sha256(SOURCE)==manifest['source_sha256'];rows=[];hashes={};encoders={};shared=manifest['shared_module_hashes'];initials={}
 for model in ['C6','C7']:
  cfg=OmegaConf.load(OUT/model/'hydra.yaml');ec=OUT/model/'checkpoints/model_5.pth'
  assert sha256(ec)==manifest['encoder_checkpoints'][model]['sha256'];encoders[model]=dict(path=str(ec),sha256=sha256(ec))
  for mode in ['direct','residual']:
   for seed in [0,1,2]:
    if time.time()-started>900:raise RuntimeError('CPU15-minute audit budget exceeded')
    run=DEST/'fits'/f'{model}_{mode}_seed{seed}';complete=json.loads((run/'complete.json').read_text());assert complete['state']=='complete' and complete['steps']==10000 and complete['resumed_from']==0
    assert sha256(run/'checkpoint_latest.pt')==complete['checkpoint_sha256']
    cp=run/'predictor_step10000.pt';wm,cfg2,p,components=assemble(ec,SOURCE,cp,cfg)
    assert p['step']==10000 and p['protocol']['mode']==mode and p['protocol']['seed']==seed
    assert state_hash(wm.encoder)==manifest['encoder_checkpoints'][model]['encoder_state_hash']
    assert state_hash(wm.action_encoder)==shared['action'] and state_hash(wm.proprio_encoder)==shared['proprio']
    init=state_hash(fresh(cfg,seed,'cpu'));assert init==p['protocol']['initial_predictor_hash'];initials.setdefault(seed,init);assert initials[seed]==init
    data=np.load(DEST/'cache'/f'{model}_val_default.npz');x=torch.from_numpy(data['z'][:4,:3].copy());data.close();errors=[]
    with torch.no_grad():
     for n in [1,3]:
      expected=predictor_output(wm.predictor,x[:,:n],mode);actual=wm.predict(x[:,:n,None])[:,:,0];err=float((expected-actual).abs().max());assert err<1e-6;errors.append(err)
    before=state_hash(wm);cem_checked=False
    if seed==0:
     # Synthetic normalized tensors: tests native CEM code path, not task success.
     obs={'visual':torch.rand(1,1,3,224,224),'proprio':torch.zeros(1,1,wm.proprio_encoder.patch_embed.in_channels)}
     from types import SimpleNamespace
     planner=CEMPlanner(horizon=3,topk=2,num_samples=8,var_scale=1,opt_steps=1,eval_every=-1,wm=wm,action_dim=10,objective_fn=create_objective_fn(alpha=1,base=2,mode='staged'),preprocessor=SimpleNamespace(transform_obs=lambda o:o),evaluator=None,wandb_run=DummyWandbRun(),log_filename=None)
     actions,_=planner.plan(obs,obs);assert actions.shape==(1,3,10) and torch.isfinite(actions).all();assert state_hash(wm)==before;cem_checked=True
    if model=='C7' and mode=='direct' and seed==0:
     package=PRIVATE/'C7_direct_seed0_compatibility_package';(package/'checkpoints').mkdir(parents=True,exist_ok=True)
     OmegaConf.save(cfg2,package/'hydra.yaml');torch.save(dict(**{k:v for k,v in components.items() if v is not None},epoch=5,encoder_epoch=5,predictor_step=10000,artifact_kind='compatibility_only_existing_cross_color_fresh_predictor'),package/'checkpoints/model_fresh10000.pth')
     loaded=load_model(package/'checkpoints/model_fresh10000.pth',cfg2,1,'cpu').eval()
     with torch.no_grad():assert torch.allclose(wm.predict(x[:,:,None]),loaded.predict(x[:,:,None]),atol=1e-6,rtol=1e-6)
    rows.append(dict(fit=run.name,checkpoint=str(cp),checkpoint_sha256=sha256(cp),steps=10000,mode=mode,predictor_seed=seed,initial_predictor_hash=init,shared_action_hash=state_hash(wm.action_encoder),shared_proprio_hash=state_hash(wm.proprio_encoder),native_predict_max_abs_error=max(errors),native_cem_synthetic_cpu_smoke=cem_checked,fit_hours=complete['elapsed_seconds']/3600))
    hashes[str(cp)]=sha256(cp);del wm,components,p
    print('Validated',run.name,flush=True)
 s7=OUT/'same_window_controls/S7';cfg=OmegaConf.load(s7/'hydra.yaml');cp=s7/'checkpoints/model_5.pth';encoders['S7']=dict(path=str(cp),sha256=sha256(cp))
 for seed in [0,1,2]:assert state_hash(fresh(cfg,seed,'cpu'))==initials[seed]
 t=np.load(DEST/'cache/C7_train_default.npz');pairs=t['pairs'];assert len(np.unique(pairs,axis=0))==8192
 order=np.random.default_rng(20261206).permutation(8192);subsets={str(n):order[:n].tolist() for n in [1024,4096,8192]};(PRIVATE/'nested_training_rows.json').write_text(json.dumps(subsets)+'\n')
 q=Path('/home/jinwoo/adajepa-visual-robustness/long_training_20261202');status={str(i):json.loads((q/f'gpu{i}_status.json').read_text()) for i in range(3)}
 timing=[]
 for f in (q/'jobs').glob('pusht_eval_*/status.json'):
  r=json.loads(f.read_text())
  if r.get('state')=='complete' and r.get('elapsed_seconds'):timing.append(r['elapsed_seconds']/3600)
 audit=dict(state='cpu_compatibility_passed_not_deployed',fits=rows,encoder_checkpoints=encoders,shared_reference=dict(path=str(SOURCE),sha256=sha256(SOURCE),module_hashes=shared),predictor_initializations_match_s7_c7=True,training_rows=8192,unique_physical_window_tuples=len(np.unique(pairs,axis=0)),distinct_dataset_episode_indices=len(np.unique(pairs[:,0])),nested_row_file=str(PRIVATE/'nested_training_rows.json'),nested_row_sha256=sha256(PRIVATE/'nested_training_rows.json'),gpu_status=status,training_hours_12=sum(r['fit_hours'] for r in rows),historical_on_deployment_hours=dict(n=len(timing),minimum=min(timing),median=statistics.median(timing),maximum=max(timing)),cpu_seconds=time.time()-started,code_sha256=sha256(__file__),new_training=False,new_deployment=False)
 (PUB/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print('AUDIT COMPLETE',audit['cpu_seconds'])
if __name__=='__main__':main()
