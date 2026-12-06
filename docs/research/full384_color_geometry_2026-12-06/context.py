"""Verify existing deployment outcomes; contextual join, no new deployments."""
from pathlib import Path
import csv,json,importlib.util,hashlib,statistics
P=Path(__file__).resolve().parent;D=P.parent
spec=importlib.util.spec_from_file_location('existing_deployment',P.parents[2]/'scripts/pusht_deployment_seeds.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
def read(f):return list(csv.DictReader(f.open()))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def main():
 source=D/'status_audit_2026-12-05/deployment_verified.json';cells=json.loads(source.read_text())['cells'];raw=[];joined=[]
 actions=read(D/'subspace_geometry_followup_2026-12-02/matched_model_summary.csv');geom=read(P/'geometry_pairs.csv');q=read(P/'cached_prediction.csv')
 for model in ('D7','S7','C7'):
  rows=[r for r in cells if r['model']==model and r['color']=='redBlock'];assert len(rows)==5
  for r in rows:
   out=Path(r['path']);outcomes=d.terminal_outcomes(out);assert len(outcomes)==50 and sum(outcomes.values())==r['successes'];assert sha(out/'complete.json')==r['marker_sha256'];raw.append(dict(model=model,evaluation_seed=r['evaluation_seed'],successes=sum(outcomes.values()),tasks=50,path=str(out),marker_sha256=r['marker_sha256']))
  g=next(r for r in geom if r['model']==model and r['dimension']=='384' and r['color_a']=='default' and r['color_b']=='redBlock');a=next(r for r in actions if r['model']==model and r['color']=='redBlock' and r['horizon']=='3');qq=next(r for r in q if r['model']==model and r['dimension']=='384' and r['color']=='redBlock')
  joined.append(dict(model=model,geometry_cohort='128windows21trajectories',full384_distance_spearman=g['distance_spearman'],full384_spread_ratio=g['radius_ratio'],cached_temporal_Q_128windows=qq['visual_Q'],action_response_cohort='15starts32candidatesH3',action_response_cosine=a['response_cosine'],action_response_nse_mean_of_starts=a['response_nrmse2'],deployment_cohort='5evaluationseeds50tasks_each_fixed_training_seed0',red_success_pct=100*sum(r['successes'] for r in rows)/250))
 for name,rr in [('deployment_verified.csv',raw),('performance_context.csv',joined)]:
  with (P/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
 provenance=dict(inputs={str(f):sha(f) for f in [source,D/'subspace_geometry_followup_2026-12-02/matched_model_summary.csv']},verified_cells=15,verified_tasks=750,statistics='Context only; no three-model correlation significance or causal claim',code_sha256=sha(Path(__file__)))
 (P/'performance_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 print(joined)
if __name__=='__main__':main()
