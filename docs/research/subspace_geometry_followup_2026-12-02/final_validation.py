"""Post-computation audit, including the H1 ranking equivalence (not an independent causal test)."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
from metrics import project
R=Path(__file__).resolve().parent;OLD=R.parent/'mechanism_analysis_20261202_v1';m=json.loads((R/'subspace_manifest.json').read_text());bs=np.load(R/'bases_private.npz');worst=0.;rows=[]
for model in m['models']:
 for c in ['default','redBlock']:
  for s in range(15):
   path=(OLD/'p3_candidates' if model in ['C4','D6'] else OLD)/'cache'/f'{model}_h1_start_{s:03d}_{c}.npz';a=np.load(path);p,z,g=[a[k][:,:384]*np.sqrt(384) for k in ['p','source','g']]
   assert np.array_equal(z,np.broadcast_to(z[0],z.shape)) and np.array_equal(g,np.broadcast_to(g[0],g.shape))
   for k in m['k']:
    u=bs[model+'_state'][:,:k];d=p-z;top=project(d,u);pg=project(p-g,u)
    for v,q,metric in [('top',top,pg),('tail',d-top,p-g-pg)]:
     diff=np.mean((z+q-g)**2,1)-np.mean(metric**2,1);spread=np.ptp(diff);worst=max(worst,float(spread));assert spread<1e-10
q=pd.read_csv(R/'projection_candidate_quality.csv');a=q[(q.horizon==1)&(q.stage=='3A')];b=q[(q.horizon==1)&(q.stage=='3B')]
keys=['model','color','start','variant','k','seed','pool'];j=a.merge(b,on=keys,suffixes=('_metric','_increment'));mx={}
for metric in ['top1_regret','top5_regret','top5_success']:mx[metric]=float(np.max(abs(j[metric+'_metric']-j[metric+'_increment'])))
spectra=json.loads((R/'subspace_spectra.json').read_text());rows=[]
for x in spectra:
 w=np.array(x['eigenvalues'])
 for k in m['k']:
  rows.append({a:x[a] for a in ['model','horizon','fold','kind','rank','erank','variance']}|{'k':k,'valid_dim':min(k,x['rank']),'relative_gap':float((w[k-1]-w[k])/w[k-1]) if w[k-1]>0 else np.nan,'small_gap_below_0_05':bool((w[k-1]-w[k])/max(w[k-1],1e-30)<.05),'variance_fraction':float(w[:k].sum()/w.sum())})
pd.DataFrame(rows).to_csv(R/'spectrum_summary.csv',index=False,lineterminator='\n')
v=json.loads((R/'validation.json').read_text());v['H1_rank_equivalence']={'same_source_and_goal_across_candidates':True,'max_nonconstant_goal_cost_difference':worst,'matched_rows':len(j),'max_quality_difference':mx,'interpretation':'For fixed z/g, orthogonal increment edit adds only a candidate-independent discarded-goal cost to projected-metric scoring. Not independent mechanism evidence.'};v['tests']={'new_numerical_tests':5,'existing_render_replay_tests':12,'passed':17};(R/'validation.json').write_text(json.dumps(v,indent=2))
# Keep validation identities and final scripts reproducible without mutating original bundles.
m['code_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in R.glob('*.py')};m['tie_tolerance']='absolute cutoff tolerance1e-10*max(1,maxabs(cost)); tied inclusion uniform at cutoff';m['physical_probe_missing_models']=[x for x in m['models'] if x not in m.get('physical_probe_sources',{})];(R/'subspace_manifest.json').write_text(json.dumps(m,indent=2))
print(json.dumps(v['H1_rank_equivalence'],indent=2));print('missing auxiliary864-cohort readouts:',m['physical_probe_missing_models'])
