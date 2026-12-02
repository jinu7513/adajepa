"""Read-only export of completed deployment controls and candidate-bank scope."""
from pathlib import Path
import json,hashlib,sys
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
LIVE=Path('/home/jinwoo/adajepa-two-track');O=LIVE/'two_track_outputs/seed0_a5500/factorial16'
sys.path.insert(0,str(LIVE));from scripts.report_factorial16 import outcomes
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
sources={};cells=[];records=[];contrasts=[]
for color in ['default','redBlock']:
 vals={};identities={}
 for adaptive,path in [(True,O/f'same_window_controls/S7/deployment/cem/{color}'),(False,O/f'transition_geometry_followup/20261201_v1/s7_off/{color}')]:
  identity=json.loads((path/'complete.json').read_text());v=outcomes(path);assert v is not None and len(v)==50
  last={}
  for line in (path/'per_iter_logs.json').read_text().splitlines():
   r=json.loads(line);last[int(r['sample_idx'])]=r
  assert all(r['success'] or r['step']==20 for r in last.values())
  final=[json.loads(l) for l in (path/'logs.json').read_text().splitlines() if 'final_eval/success_rate' in l][-1];assert abs(sum(v.values())/50-final['final_eval/success_rate'])<1e-8
  vals[adaptive]=np.array([v[i] for i in range(50)],dtype=int);identities[adaptive]=identity
  cells.append(dict(model='S7',color=color,adaptive=adaptive,successes=sum(v.values()),episodes=50,source=str(path),identity=identity))
  records.extend(dict(model='S7',color=color,adaptive=adaptive,task=i,success=int(v[i])) for i in range(50))
  for f in ['complete.json','per_iter_logs.json','logs.json']:sources[str(path/f)]=sha(path/f)
 for field in ['checkpoint_sha256','target_sha256','episodes','seed','horizon','max_replans','planner','color']:assert identities[True][field]==identities[False][field]
 d=vals[True]-vals[False];draw=np.random.default_rng(20261246).integers(50,size=(10000,50));lo,hi=np.percentile(d[draw].mean(1),[2.5,97.5]);contrasts.append(dict(color=color,on_minus_off_pp=float(d.mean()*100),low_pp=float(lo*100),high_pp=float(hi*100),on_only=int((d==1).sum()),off_only=int((d==-1).sum()),paired_tasks=50))
pd.DataFrame(records).to_csv(R/'completed_s7_adaptation_outcomes.csv',index=False)
rows=[]
for h in [1,3]:
 for i in range(15):
  p=O/f'transition_geometry_followup/20261201_v2/full_h{h}/bank/start_{i:03}.npz';a=np.load(p)['end'];sources[str(p)]=sha(p);rows.append(dict(horizon=h,start=i,candidates=len(a),agent_x_min=float(a[:,0].min()),agent_x_max=float(a[:,0].max()),agent_y_min=float(a[:,1].min()),agent_y_max=float(a[:,1].max()),agent_outside_512_count=int(np.any((a[:,:2]<0)|(a[:,:2]>512),axis=1).sum())))
pd.DataFrame(rows).to_csv(R/'candidate_bank_scope.csv',index=False)
for p in [LIVE/'scripts/transition_geometry/s7_off_reserved.py',LIVE/'scripts/report_factorial16.py',LIVE/'scripts/eval_baseline_shape_noise.py',LIVE/'planning/adajepa_mpc.py',LIVE/'planning/cem.py',R.parent/'subspace_geometry_followup_20261202/metrics.py']:
 sources[str(p)]=sha(p)
for folder,files in {'mechanism_analysis_20261202_v1':['P2_topk_physical.csv','P2_topk_action.csv','P2_conditional_action.csv','P2_manifest.json'],'subspace_geometry_followup_20261202':['projection_candidate_quality.csv','projection_paired_contrasts.csv','subspace_energy_overlap.csv','subspace_manifest.json'],'head_tail_tradeoff_20261202':['physical_action_probes.csv']}.items():
 for f in files:p=R.parent/folder/f;sources[str(p)]=sha(p)
(R/'supporting_evidence_manifest.json').write_text(json.dumps(dict(sources=sources,code_sha256=sha(__file__),completed_deployments=cells,paired_adaptation_contrasts=contrasts,bootstrap_draws=10000,bootstrap_seed=20261246,scope='Read-only reuse. These OFF jobs were launched by the earlier authorized queue, not this diagnostic task. Path v1 here is deployment provenance, not invalid color-v1 counterfactual rendering.'),indent=2))
print(json.dumps(contrasts,indent=2))
