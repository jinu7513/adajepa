"""CPU-only H3 magnitude, candidate variance and common-bias diagnostics."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'2')
from pathlib import Path
import csv,json,hashlib
import numpy as np
from scipy.stats import spearmanr,pearsonr
P=Path(__file__).resolve().parent;D=P.parent
MODELS=['D6','D7','S0','S7','C0','C4','C5','C6','C7']
OLD=Path('/home/jinwoo/adajepa-visual-robustness/reports/mechanism_analysis_20261202_v1')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
 with (P/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def metrics(p,y,g,scale):
 assert p.shape==y.shape==(32,384) and np.isfinite(p).all() and np.isfinite(y).all()
 assert np.allclose(g,g[0])
 mu=p.mean(0);nu=y.mean(0);a=p-mu;b=y-nu;bias=mu-nu
 np_=np.linalg.norm(a,axis=1);ny=np.linalg.norm(b,axis=1);vp=np.mean(np_**2);vy=np.mean(ny**2);assert vy>1e-20
 dot=np.sum(a*b,axis=1);eps=max(1e-10,1e-8*np.sqrt(max(vp,vy)));ok=(np_>eps)&(ny>eps)
 mag=np.mean((np_-ny)**2)/vy;direction=2*np.mean(np_*ny-dot)/vy;response=np.mean(np.sum((a-b)**2,1))/vy
 centroid=np.sum(bias*bias)/vy;endpoint=np.mean(np.sum((p-y)**2,1))/vy
 assert np.allclose(mag+direction,response,rtol=1e-10,atol=1e-10)
 assert np.allclose(centroid+response,endpoint,rtol=1e-10,atol=1e-10)
 # Population candidate variance (trace covariance) equals squared response RMS.
 cy=b.T@b/len(b);cp=a.T@a/len(a);covgap=np.linalg.norm(cp-cy)/np.linalg.norm(cy)
 def erank(a):
  ev=np.maximum(np.linalg.eigvalsh(a@a.T/len(a)),0);ev=ev[ev>max(ev.max()*1e-10,1e-20)];q=ev/ev.sum();return float(np.exp(-sum(q*np.log(q))))
 goal=g[0];e=a-b;truecost=np.sum((y-goal)**2,1);predcost=np.sum((p-goal)**2,1)
 anchor=2*(b@bias);resp=2*(e@(nu-goal))+np.sum(a*a-b*b,1);inter=2*(e@bias)
 center=lambda x:x-x.mean()
 gap=center(predcost-truecost);assert np.allclose(center(anchor+resp+inter),gap,rtol=1e-9,atol=1e-9)
 costsd=np.sqrt(np.mean(center(truecost)**2));assert costsd>1e-12
 return dict(cosine=float(np.mean(dot[ok]/(np_[ok]*ny[ok]))),actual_response_rms=float(np.sqrt(vy)),predicted_response_rms=float(np.sqrt(vp)),amplitude_ratio=float(np.sqrt(vp/vy)),variance_ratio=float(vp/vy),amplitude_abs_error=float(abs(np.sqrt(vp/vy)-1)),paired_magnitude_nse=float(mag),direction_nse=float(direction),response_nse=float(response),centroid_nse=float(centroid),endpoint_nse=float(endpoint),actual_candidate_variance_over_train=float(vy/scale),predicted_candidate_variance_over_train=float(vp/scale),centroid_error_over_train_radius=float(np.linalg.norm(bias)/np.sqrt(scale)),covariance_relative_frobenius=float(covgap),actual_response_erank=erank(b),predicted_response_erank=erank(a),goal_centered_cost_nrmse=float(np.sqrt(np.mean(gap*gap))/costsd),goal_anchor_term_rms=float(np.sqrt(np.mean(center(anchor)**2))/costsd),goal_response_term_rms=float(np.sqrt(np.mean(center(resp)**2))/costsd),goal_interaction_term_rms=float(np.sqrt(np.mean(center(inter)**2))/costsd))
def main():
 manifest=json.loads((D/'subspace_geometry_followup_2026-12-02/subspace_manifest.json').read_text());spectra=json.loads((D/'subspace_geometry_followup_2026-12-02/subspace_spectra.json').read_text());scales={r['model']:r['variance'] for r in spectra if r['kind']=='state'}
 hashes={};rows=[]
 for m in MODELS:
  for color in ['default','redBlock']:
   for s in range(15):
    path=(OLD/'p3_candidates' if m in ['C4','D6'] else OLD)/'cache'/f'{m}_h3_start_{s:03d}_{color}.npz'
    h=sha(path);assert h==manifest['hashes'][str(path)];hashes[str(path)]=h
    with np.load(path) as f:
     assert int(f['nv'])==384
     p,y,g=[f[k][:,:384].astype(float)*np.sqrt(384) for k in ['p','y','g']]
    rows.append(dict(model=m,color=color,start=s,**metrics(p,y,g,scales[m])))
 write('per_start.csv',rows)
 rng=np.random.default_rng(20261205);indices=rng.integers(0,15,(10000,15));summary=[]
 for m in MODELS:
  for color in ['default','redBlock']:
   rr=[r for r in rows if r['model']==m and r['color']==color];assert len(rr)==15
   for key in list(rr[0])[3:]:
    v=np.array([r[key] for r in rr]);ci=np.quantile(v[indices].mean(1),[.025,.975]);summary.append(dict(model=m,color=color,metric=key,mean=float(v.mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),starts=15))
 write('summary.csv',summary)
 old=list(csv.DictReader((D/'subspace_geometry_followup_2026-12-02/matched_model_summary.csv').open()))
 for r in summary:
  if r['metric'] in ['cosine','response_nse','amplitude_ratio']:
   key={'cosine':'response_cosine','response_nse':'response_nrmse2','amplitude_ratio':'amplitude_ratio'}[r['metric']]
   v=float(next(x[key] for x in old if x['model']==r['model'] and x['color']==r['color'] and x['horizon']=='3'))
   assert abs(r['mean']-v)<2e-6,(r,v)
 reg=list(csv.DictReader((D/'paper_b_review_2026-12-03/deployment_registry.csv').open()));joined=[]
 for m in MODELS:
  for color in ['default','redBlock']:
   matches=[r for r in reg if r['model']==m and r['condition']==color and r['planner']=='cem' and r['adaptive']=='True' and r['training_seed']=='0'];assert len(matches)==1
   r=matches[0];joined.append(dict(model=m,color=color,success_seed100_pct=100*float(r['successes'])/float(r['episodes']),**{r['metric']:r['mean'] for r in summary if r['model']==m and r['color']==color}))
 write('deployment_joined.csv',joined)
 corrs=[]
 for color in ['default','redBlock']:
  rr=[r for r in joined if r['color']==color];y=[r['success_seed100_pct'] for r in rr]
  for key in list(rr[0])[3:]:
   x=[r[key] for r in rr];rho=float(spearmanr(x,y).statistic);pear=float(pearsonr(x,y).statistic)
   loo=[float(spearmanr(np.delete(x,i),np.delete(y,i)).statistic) for i in range(len(x))]
   corrs.append(dict(color=color,metric=key,n_models=9,spearman=rho,pearson=pear,leave_one_model_out_min=min(loo),leave_one_model_out_max=max(loo)))
 write('correlations.csv',corrs)
 (P/'manifest.json').write_text(json.dumps(dict(scope='Existing joint seed0 epoch5, H3,9models x2colors x15starts x32candidates; CPU2threads cached arrays only',cache_hashes=hashes,sources={str(p.relative_to(D)):sha(p) for p in [D/'subspace_geometry_followup_2026-12-02/subspace_manifest.json',D/'subspace_geometry_followup_2026-12-02/subspace_spectra.json',D/'subspace_geometry_followup_2026-12-02/matched_model_summary.csv',D/'paper_b_review_2026-12-03/deployment_registry.csv']},bootstrap_seed=20261205,bootstrap_draws=10000,code_sha256=sha(__file__)),indent=2)+'\n')
 (P/'validation.json').write_text(json.dumps(dict(cache_hashes_verified=len(hashes),per_start_identities=len(rows),decompositions=['response=magnitude+direction','endpoint=centroid+response','centered_goal_cost_error=anchor+response+interaction'],historical_metric_parity=True,training_or_inference=False),indent=2)+'\n')
 print('Completed',len(rows),'start metrics')
 for r in joined:
  if r['color']=='redBlock':print(r['model'],{k:round(r[k],3) for k in ['cosine','amplitude_ratio','variance_ratio','paired_magnitude_nse','direction_nse','centroid_nse','goal_centered_cost_nrmse','success_seed100_pct']})
if __name__=='__main__':main()
