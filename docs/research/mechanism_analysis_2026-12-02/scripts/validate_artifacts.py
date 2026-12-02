import json
from pathlib import Path
import numpy as np
from p1 import ROOT,OUT,MODELS,sha256,save
from scripts.transition_geometry.counterfactual import branch

def main():
 checks=[]
 for h in [1,3]:
  folder=OUT/f'transition_geometry_followup/20261201_v2/full_h{h}/bank';p=folder/'start_000.npz';b=dict(np.load(p));m=json.loads(p.with_suffix('.json').read_text());assert sha256(Path(m['source']))==m['source_sha256'];trace=dict(np.load(m['source']));r=branch(trace,m['origin_control'],b['actions'][0],m['seed'])
  for key,value in r.items():assert np.array_equal(value,b[key][0]),key
  checks.append(dict(test='cached exact reset+prefix replay matches all state/velocity/contact/history/render arrays',horizon=h,bank_sha256=sha256(p),source_sha256=m['source_sha256']))
 old=ROOT.parent/'spectral_diagnostics_20261202';maxdiff=0.;n=0
 for m in ['S0','C0','C7','D7','S7']:
  for h in [1,3]:
   for i in range(15):
    for c in ['default','redBlock']:
     p=old/f'{m}_e5/h{h}_start_{i:03d}_{c}.npz';a=dict(np.load(p));b=dict(np.load(ROOT/'cache'/f'{m}_h{h}_start_{i:03d}_{c}_costs.npz'))
     for x,y in [('predicted_visual_plus_proprio','P'),('actual_visual_plus_proprio','E')]:
      diff=float(np.max(abs(a[x]-b[y])));maxdiff=max(maxdiff,diff);assert np.allclose(a[x],b[y],atol=1e-5,rtol=1e-5),(p,x,diff)
     n+=1
 checks.append(dict(test='native cost agrees with previously cached independent frozen inference',comparisons=n,maximum_absolute_difference=maxdiff))
 data=json.loads((ROOT/'p1_rows.json').read_text());count=0;ties=[]
 for r in data['ladder']+data['oracle']:
  a=np.load(ROOT/'cache'/f"{r['model']}_h{r['horizon']}_{r['start']}_{r['color']}_costs.npz");idx=r['chosen_candidate_id'];assert np.isclose(a['T'][idx],r['selected_physical_cost']);count+=1
 # Explicitly expose tied-control candidate-id artifacts and uniform tie-break expectations.
 for p in sorted((ROOT/'cache').glob('*_costs.npz')):
  a=np.load(p)
  for method in ['copy','no_action']:
   cost=a[method];ii=np.flatnonzero(np.isclose(cost,cost.min(),atol=1e-12,rtol=0));ties.append(dict(file=p.name,method=method,min_tie_candidates=len(ii),stable_index=int(np.argmin(cost)),tie_uniform_expected_physical_cost=float(a['T'][ii].mean()),tie_uniform_expected_regret=float(a['T'][ii].mean()-a['T'].min()),tie_uniform_expected_success=float(a['success'][ii].mean())))
 save(ROOT/'P1_tied_controls.json',dict(note='Stable-tie choices in main CSV are index0, frequently the H3 goal. Undefined rank + uniform-tie expectations are the meaningful controls. Top-k overlap for constant costs is ordering-dependent.',rows=ties));checks.append(dict(test='selected candidate IDs match physical metrics for every reported pool',rows=count))
 save(ROOT/'artifact_validation.json',dict(state='passed',checks=checks))
 print(checks)
if __name__=='__main__':main()
