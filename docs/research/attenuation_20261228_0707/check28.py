from common import *
def validate():
 v=locked();a=read(out/'audit.json');assert a['order']
 assert all(sha(cache/t)==h for t,h in a['inputs'].items())
 summary=rows(out/'metrics_by_seed.csv')
 assert {(t['model'],int(t['seed']),t['color']) for t in summary}==set(itertools.product(models,range(3),C)) and len(summary)==162
 residual={t:max(abs(float(v[t])) for v in summary if v['color']!='Default') for t in ['residual_U','residual_tracking']}
 assert max(residual.values())<1e-10
 assert len(rows(out/'energy_starts.csv'))==2430 and len(rows(out/'geometry.csv'))==324
 z=rows(out/'cost_audit.csv');assert len(z)==540 and all(t['same_order']==t['same_best']=='1' and t['anchor_exact']=='True' for t in z)
 c=rows(out/'costs.csv');assert len(c)==24300
 native=[t for t in c if t['mode']=='native']
 def diff(q,f,keys):return max(abs(sum(float(t[k]) for k in keys)-float(t[f])) for t in q)
 residual['cost_variance']=diff(native,'varTotal',['varV','varP','twice_cov'])
 residual['gap_squared']=diff(native,'visual_gap2',['linear_gap2','quad_gap2','gap_cross'])
 assert max(residual.values())<1e-10
 probes=rows(out/'probes.csv');assert all(int(t['n'])=={'all':480,'contact':220,'free':260}[t['group']] for t in probes)
 assert len([t for t in probes if t['mode']=='within'])==162*5*2*3
 checks=rows(out/'probe_settings.csv')
 unscaled=[(r['model'],r['seed'],r['color']) for r in checks if r['target']=='agent_delta' and float(r['alpha'])<=0]
 assert len(probes)==162*13*2*3-len(unscaled)*3*2*3
 assert all(np.isfinite(float(t['mae'])) and np.isfinite(float(t['rmse'])) for t in probes)
 mp={tuple(t[k] for k in ['model','seed','color','mode','source','target','group']):t for t in probes}
 for r in rows(out/'probe_summary.csv'):
  if r['seed']!='mean':
   t=mp[tuple(r[k] for k in ['model','seed','color','mode','source','target','group'])]
   assert np.isclose(float(t[r['metric']]),float(r['value']))
 assert len(rows(out/'deployment_join.csv'))==54
 dep=read(out/'deployment_validation.json')
 assert dep['production']==50*dep['completed']
 assert all(len(rows(out/f))>0 for f in ['paired_diagnostics.csv','contact_summary.csv','cost_summary.csv'])
 parity=max(float(np.load(cache/f'{m}_{i}_{k}.npz')['parity']) for m,i in fits for k in range(18))
 assert parity<=.002
 save(out/'validation.json',dict(time=stamp(),offline='passed',fits=9,conditions=18,raw_starts=2430,contact=220,free=260,physical_parents=15,cluster_draws=10000,seed=1215,panel_anchor_check='rtol 1e-7 atol .002',max_probe_anchor_difference=parity,cost_order_exact=540,cost_anchor_totals_exact=540,panel_strict_cost_failures=sum(t['panel_cost_pass']=='False' for t in z),panel_max_abs=max(float(t['max_abs']) for t in z),max_identity_errors=residual,probe_rows=len(probes),missing_inverse_scale=unscaled,deployment_completed=dep['completed'],deployment_pending=len(dep['pending']),queue_at_check=sha(queue),queue_unchanged=sha(queue)==v['queue']))
if __name__=='__main__':validate()
