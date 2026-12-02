"""Verify existing full-model CEM outcomes; never launch or count top-k deployment."""
from pathlib import Path
import sys,json,hashlib
R=Path(__file__).resolve().parent;LIVE=Path('/home/jinwoo/adajepa-two-track');sys.path.insert(0,str(LIVE))
from scripts.report_factorial16 import outcomes
O=LIVE/'two_track_outputs/seed0_a5500/factorial16';cells=[];sources={};sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
for c in ['default','redBlock','snp1','snp5','L']:
 p=O/f'same_window_controls/S7/deployment/cem/{c}' if c in ['default','redBlock'] else O/f'same_window_ood_20261202/S7/{c}';identity=json.loads((p/'complete.json').read_text());v=outcomes(p);assert v is not None and len(v)==50;assert identity['checkpoint_sha256']=='9f0608af861b76b874d0be12ef898ec67eaa0631f358e7791195b5daa2ae0449' and identity['adaptive'] is True
 final=[json.loads(l) for l in (p/'logs.json').read_text().splitlines() if 'final_eval/success_rate' in l][-1];assert abs(final['final_eval/success_rate']-sum(v.values())/50)<1e-8
 for f in ['complete.json','per_iter_logs.json','logs.json']:sources[str(p/f)]=sha(p/f)
 cells.append(dict(condition=c,successes=sum(v.values()),episodes=50,success_rate=sum(v.values())/50,representation='full native; NOT top-k',source=str(p),identity=identity))
for p in [LIVE/'scripts/report_factorial16.py',R.parent/'subspace_geometry_followup_20261202/projection_candidate_quality.csv',R.parent/'subspace_geometry_followup_20261202/projection_paired_contrasts.csv']:
 sources[str(p)]=sha(p)
(R/'reused_deployment_manifest.json').write_text(json.dumps(dict(cells=cells,sources=sources,code_sha256=sha(__file__),no_new_deployment=True),indent=2));print([(r['condition'],r['successes']) for r in cells])
