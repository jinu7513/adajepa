"""Prepare commands only. Does not launch training or planning."""
import json,sys,copy
from pathlib import Path
LIVE=Path('/home/jinwoo/adajepa-two-track');sys.path.insert(0,str(LIVE))
from scripts.factorial16 import OUT,train_command
R=Path(__file__).resolve().parents[1]/'docs/research/paper_b_predictor_compatible'
rows=json.loads((OUT/'manifest.json').read_text())+json.loads((OUT/'same_window_controls/manifest.json').read_text());jobs=[]
for name in ['D0','D7','S7','C7']:
 for seed in [1,2]:
  r=copy.deepcopy(next(x for x in rows if x['id']==name));r.update(seed=seed,epochs=5,checkpoint_epochs=[3,5],output=str(OUT/'paper_b_joint_replications'/f'seed{seed}'/name));jobs.append({'model':name,'seed':seed,'state':'requires_explicit_compute_approval','row':r,'training_argv':train_command(r),'run_cwd':str(LIVE),'admission':'Do not execute argv without shared GPU admission/reservation locks and no compute PID; re-audit deferred seed1 runs first.'})
(R/'seed_jobs_proposed.json').write_text(json.dumps(jobs,indent=2))
maze=Path('/home/jinwoo/adajepa-point-maze');jobs=[]
for name in ['D0','S0','C0','D7','S7','C7']:
 cp=maze/'outputs/epochs20'/name/'checkpoints/model_20.pth'
 for color in ['default','redBlock']:
  cmd=['bash',str(maze/'maze_python.sh'),'plan.py','--config-name','adajepa_plan_cem_maze',f'ckpt_base_path={maze}/outputs/epochs20',f'model_name={name}','model_epoch=20','seed=100','n_evals=50','goal_source=hard','eval_data_path=/home/jinwoo/adajepa-experiments/data_full/point_maze_medium','env_kwargs_override='+('{color: redBlock}' if color=='redBlock' else 'null'),f'hydra.run.dir={maze}/eval_outputs/paper_b/{name}/{color}']
  jobs.append(dict(model=name,color=color,checkpoint=str(cp),checkpoint_exists=cp.exists(),state='blocked_no_final_checkpoint' if not cp.exists() else 'requires_evaluation_identity_audit',argv=cmd,cwd=str(maze),guards=['shared GPU leases and no other compute PID','verify model/data hashes and exact paired hard-goal identities','resolve template config and confirm inherited encoder+predictor adaptation','50 terminal outcomes and success distance<0.5 required; persist target identities and final marker']))
(R/'medium_evaluation_templates.json').write_text(json.dumps(jobs,indent=2));print('8 seed job proposals and12 gated Medium evaluation templates; none launched')
