"""Reference-action and action-assignment controls on existing joint H1 caches."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
OLD=Path('/home/jinwoo/adajepa-visual-robustness/reports/mechanism_analysis_20261202_v1')
BANK=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/transition_geometry_followup/20261201_v2/full_h1/bank')
MODELS=['D7','S7','C7'];COLORS=['default','redBlock']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
 with (R/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def metric(x,y):
 ex=np.mean(np.sum(x*x,1));ey=np.mean(np.sum(y*y,1));assert ex>1e-12
 nx=np.linalg.norm(x,axis=1);ny=np.linalg.norm(y,axis=1);ok=(nx>1e-10)&(ny>1e-10)
 return dict(actual_rms=float(np.sqrt(ex)),predicted_rms=float(np.sqrt(ey)),amplitude_ratio=float(np.sqrt(ey/ex)),response_nse=float(np.mean(np.sum((x-y)**2,1))/ex),cosine=float(np.mean(np.sum(x[ok]*y[ok],1)/nx[ok]/ny[ok])) if ok.any() else None,valid_cosines=int(ok.sum()))
def main():
 historical=json.loads((R.parent/'subspace_geometry_followup_2026-12-02/subspace_manifest.json').read_text())
 assert json.loads((BANK/'contract.json').read_text())['version']=='live-shape-color-v2'
 provenance={};starts=[];bankinfo=[];rng=np.random.default_rng(20261204)
 permutations=[np.argsort(rng.random((999,32)),axis=1) for _ in range(15)]
 boot=np.random.default_rng(20261205).integers(0,15,(10000,15))
 for s in range(15):
  path=BANK/f'start_{s:03d}.npz';meta=json.loads(path.with_suffix('.json').read_text());digest=sha(path)
  assert digest==meta['bank_sha256']==historical['hashes'][str(path)];provenance[str(path)]=digest
  with np.load(path) as a:
   for k in ['history','history_states','start','full_start']:assert np.array_equal(a[k],np.broadcast_to(a[k][0],a[k].shape)),(s,k)
   acts=a['actions'];assert acts.shape==(32,5,2) and len(np.unique(acts.reshape(32,-1),axis=0))==32
   assert a['history_actions'].shape==(2,10)
   assert not np.any(np.all(acts==0,axis=(1,2)))
   end=a['end'];block=end[:,2:4]-end[0,2:4];agent=end[:,:2]-end[0,:2]
   bankinfo.append(dict(start=s,episode=meta['episode'],agent_relative_rms_px=float(np.sqrt(np.sum(agent[1:]**2,axis=1).mean())),block_relative_rms_px=float(np.sqrt(np.sum(block[1:]**2,axis=1).mean())),previous_contact=meta['previous_contact']))
  starts.append(meta['episode'])
 assert len(set(starts))==15
 rows=[];summary=[];nullrows=[];checks=[]
 for m in MODELS:
  for c in COLORS:
   nulls=[]
   for s in range(15):
    path=OLD/'cache'/f'{m}_h1_start_{s:03d}_{c}.npz';digest=sha(path);assert digest==historical['hashes'][str(path)];provenance[str(path)]=digest
    with np.load(path) as a:
     assert int(a['nv'])==384
     assert np.allclose(a['source'],a['source'][0],atol=1e-10,rtol=0)
     assert np.allclose(a['no_action'],a['no_action'][0],atol=1e-8,rtol=0)
     y=a['y'][:,:384]*np.sqrt(384);p=a['p'][:,:384]*np.sqrt(384)
     assert np.isfinite(y).all() and np.isfinite(p).all()
    yc=y-y.mean(0);pc=p-p.mean(0)
    assert np.isclose(np.mean(np.sum((p-y)**2,1)),np.sum((p.mean(0)-y.mean(0))**2)+np.mean(np.sum((pc-yc)**2,1)),rtol=1e-8)
    for method,x,z in [('reference0',y[1:]-y[0],p[1:]-p[0]),('candidate_centered',yc,pc)]:
     rows.append(dict(model=m,color=c,start=s,episode=starts[s],method=method,**metric(x,z)))
    ey=np.mean(np.sum(yc*yc,1));ep=np.mean(np.sum(pc*pc,1));gram=pc@yc.T
    perm=permutations[s];null=(ey+ep-2*gram[perm,np.arange(32)].mean(1))/ey;nulls.append(null)
    assert np.isclose((ey+ep-2*np.trace(gram)/32)/ey,rows[-1]['response_nse'])
   nullavg=np.mean(nulls,axis=0);sub=[r for r in rows if r['model']==m and r['color']==c and r['method']=='candidate_centered'];observed=np.mean([r['response_nse'] for r in sub])
   nullrows.append(dict(model=m,color=c,observed_mean_start_nse=observed,shuffle_expected_nse=float(np.mean([1+r['amplitude_ratio']**2 for r in sub])),shuffle_mean_nse=float(nullavg.mean()),shuffle_p_lower=float((1+np.sum(nullavg<=observed))/1000),shuffle_draws=999))
   for method in ['reference0','candidate_centered']:
    sub=[r for r in rows if r['model']==m and r['color']==c and r['method']==method]
    for key in ['cosine','actual_rms','predicted_rms','amplitude_ratio','response_nse']:
     values=np.array([r[key] for r in sub]);lo,hi=np.quantile(values[boot].mean(1),[.025,.975]);summary.append(dict(model=m,color=c,method=method,metric=key,mean=float(values.mean()),ci_low=float(lo),ci_high=float(hi),starts=15))
   checks.append(f'{m}/{c}:15 hashed caches; source and zero-future-action predictions constant; native candidate responses nonzero; decomposition and permutation algebra verified')
 write('per_start.csv',rows);write('summary.csv',summary);write('action_shuffle.csv',nullrows);write('physical_bank.csv',bankinfo)
 (R/'manifest.json').write_text(json.dumps(dict(branch='research/paper-b-predictor-compatible',entry_head='235f1ce510ebb53b3d23c7c7475eb9f1bffa49e3',checkpoints={m:historical['checkpoints'][m] for m in MODELS},source_hashes=provenance,checks=checks,reference='recorded candidate0; not zero action',cohort='H1:15starts x32actions; default/red; original joint seed0 epoch5',visual='384D only; unscale native visual by sqrt384; predictor retains proprio/action/history',permutation_seed=20261204,bootstrap_seed=20261205,compute='cache-only CPU2threads; no inference/training/deployment',script_sha256=sha(__file__)),indent=2)+'\n')
 fig,axs=plt.subplots(1,3,figsize=(13,4));x=np.arange(3)
 for ax,key,title in zip(axs,['cosine','amplitude_ratio','response_nse'],['Action-relative direction cosine','Predicted / actual response RMS','Response error / zero-response error']):
  for c,off,color in [('default',-.16,'#777777'),('redBlock',.16,'#cf3f40')]:
   rr=[next(r for r in summary if r['model']==m and r['color']==c and r['method']=='reference0' and r['metric']==key) for m in MODELS]
   means=np.array([r['mean'] for r in rr]);err=np.array([[r['mean']-r['ci_low'] for r in rr],[r['ci_high']-r['mean'] for r in rr]])
   ax.bar(x+off,means,.3,color=color,label=c.replace('redBlock','red'));ax.errorbar(x+off,means,yerr=err,fmt='none',ecolor='black',capsize=3)
  ax.set_xticks(x,MODELS);ax.set_title(title,fontsize=10)
  if key!='cosine':ax.axhline(1,c='black',ls='--',lw=1)
  ax.legend(fontsize=8)
 fig.suptitle('Fixed history, changed future actions: reference = recorded action0\nJoint predictors, visual outputs; H1;95% start-bootstrap intervals',fontsize=12);fig.tight_layout()
 for ext in ['png','pdf']:fig.savefig(R/f'action_response.{ext}',dpi=140,bbox_inches='tight')
 plt.close(fig)
 print(json.dumps(dict(reference=[r for r in summary if r['method']=='reference0' and r['metric'] in ['cosine','response_nse','amplitude_ratio']],shuffle=nullrows),indent=2))
if __name__=='__main__':main()
