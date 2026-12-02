"""Curate public derived artifacts, without private features/bases/checkpoints/logs."""
from pathlib import Path
import hashlib,json,gzip,shutil
import pandas as pd
R=Path(__file__).resolve().parent;OLD=R.parent/'mechanism_analysis_20261202_v1'
g=pd.read_csv(R/'geometry_summary.csv');g=g[g.k==16].pivot(index=['model','horizon','color'],columns='metric',values='mean').reset_index()
q=pd.read_csv(R/'candidate_summary.csv');q=q[(q.stage=='3A')&(q.variant=='full_native')&(((q.horizon==3)&(q.pool=='goal_excluded31'))|((q.horizon==1)&(q.pool=='all32')))];q=q.pivot(index=['model','horizon','color'],columns='metric',values='mean').reset_index();x=g.merge(q,on=['model','horizon','color'])
r=pd.read_csv(OLD/'P3a_Rk.csv');r=r[r.k==16][['model','color','R_observed','R_predicted']].rename(columns={'R_observed':'reused_temporal_R16_observed_864cohort','R_predicted':'reused_temporal_R16_predicted_864cohort'});x=x.merge(r,on=['model','color'],how='left');x.to_csv(R/'matched_model_summary.csv',index=False,lineterminator='\n')
reused={}
for p in R.glob('reused_*'):
 if p.name=='reused_sources.json':continue
 name=p.name.removeprefix('reused_');old=OLD/name
 reused[p.name]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'original_path':str(old) if old.exists() else 'corrected robustness suite results; source paths in subspace_manifest physical_probe_sources'}
reused['P2_manifest.json']={'original_path':str(OLD/'P2_manifest.json'),'sha256':hashlib.sha256((OLD/'P2_manifest.json').read_bytes()).hexdigest()}
(R/'reused_sources.json').write_text(json.dumps(reused,indent=2))
for name in ['projection_candidate_quality.csv','projection_error_cost.csv','subspace_energy_overlap.csv','intervention_physical_probe.csv','candidate_phase_summary.csv']:
 with open(R/name,'rb') as src,open(R/(name+'.gz'),'wb') as dst:
  with gzip.GzipFile(filename='',mode='wb',fileobj=dst,mtime=0) as out:shutil.copyfileobj(src,out)
(R/'AUDIT_UPDATE.md').write_text((R/'AUDIT_UPDATE.md').read_text().split('\n## Completion addendum')[0]+'''\n## Completion addendum

The CPU extraction and cached analysis completed.17 numerical/render/replay tests passed.540 cached endpoints,30 physical banks and all9 checkpoint identities were checked.3A decompositions and3B H1 edits are complete; no H3 intervened rollouts or new training/deployment. H1 unscaled projection rankings are mathematically identical to corresponding3A metric rankings, verified16,740 rows: do not double-count this evidence. S0/S7 lack the864-window auxiliary intervention physical-readout cache, so those optional cells stay unavailable. Existing P2 readouts remain separate. S7 SNP5 finished34/50 at13:20EST; L continues and SNP1 is queued in the separately authorized worker.\n''')
print('publication artifacts ready')
