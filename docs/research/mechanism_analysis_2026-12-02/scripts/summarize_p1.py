"""Paired start-level estimates; candidate branches are NOT independent units."""
import json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent
MODELS=['S0','C0','C5','C6','C7','D7','S7']
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def ci(v):
 v=np.asarray(v,float);v=v[np.isfinite(v)]
 if not len(v):return dict(n=0,mean=None,low=None,high=None)
 ix=np.random.default_rng(20261209).integers(len(v),size=(10000,len(v)));boot=v[ix].mean(1)
 return dict(n=len(v),mean=float(v.mean()),low=float(np.quantile(boot,.025)),high=float(np.quantile(boot,.975)))
def main():
 data=json.loads((ROOT/'p1_rows.json').read_text());rows=data['ladder']+data['oracle'];metrics=['spearman','kendall','regret','top5_regret','top5_mean_cost','top5_success_fraction','top5_overlap','selected_success','pairwise_agreement','P_E_spearman'];summary=[];contrasts=[]
 def select(model,h,color,method,pool):return {r['start']:r for r in rows if r['model']==model and r['horizon']==h and r['color']==color and r['method']==method and r['pool']==pool}
 def pair(a,b,key):
  keys=sorted(a.keys()&b.keys());return [float(a[k][key])-float(b[k][key]) for k in keys if a[k][key] is not None and b[k][key] is not None]
 for h in [1,3]:
  for pool in ['all32','exclude_exact_goal','contact','no_contact']:
   for model in MODELS:
    for color in ['default','redBlock']:
     sets={m:select(model,h,color,m,pool) for m in ['P','E','C','R','copy','no_action']}
     for method,a in sets.items():
      s=dict(model=model,horizon=h,color=color,pool=pool,method=method,independent_starts=len(a),candidate_count=sum(r['candidates'] for r in a.values()))
      for key in metrics:s[key]=ci([r[key] for r in a.values() if r[key] is not None])
      summary.append(s)
     for method in ['E','C','R','copy','no_action']:
      for key in ['spearman','regret','top5_regret','selected_success']:
       contrasts.append(dict(model=model,horizon=h,color=color,pool=pool,contrast=method+' minus P',metric=key,**ci(pair(sets[method],sets['P'],key))))
    for key in ['spearman','regret','top5_regret','selected_success']:
     contrasts.append(dict(model=model,horizon=h,color='red-default',pool=pool,contrast='P red minus default',metric=key,**ci(pair(select(model,h,'redBlock','P',pool),select(model,h,'default','P',pool),key))))
   for other in ['C5','C6','C0','D7','S7','S0']:
    for color in ['default','redBlock']:
     for key in ['spearman','regret','top5_regret','selected_success']:
      contrasts.append(dict(model='C7',horizon=h,color=color,pool=pool,contrast='C7 minus '+other,metric=key,**ci(pair(select('C7',h,color,'P',pool),select(other,h,color,'P',pool),key))))
 feasibility=[]
 for h in [1,3]:
  for pool in ['all32','exclude_exact_goal','contact','no_contact']:
   a=select('C7',h,'default','E',pool);feasibility.append(dict(horizon=h,pool=pool,independent_starts=len(a),total_candidates=sum(r['candidates'] for r in a.values()),oracle_feasible_starts=sum(r['oracle_success'] for r in a.values()),median_physical_range=float(np.median([r['physical_cost_range'] for r in a.values()])),median_unique_costs=float(np.median([r['unique_physical_costs'] for r in a.values()]))))
 save(ROOT/'P1_paired_CI.json',dict(seed=20261209,replicates=10000,unit='Independent start / trajectory (15 maximum), matched within contrasts; not branches',selection='Exploratory, unadjusted 95% percentile intervals; no equivalence claim from null interval',summary=summary,contrasts=contrasts,feasibility=feasibility))
 # Copy/no-action controls are constant across branches: ranking undefined and stable-tie choice follows candidate id0.
 out=ROOT/'figures';out.mkdir(exist_ok=True)
 for h in [1,3]:
  fig,axs=plt.subplots(2,2,figsize=(13,8),layout='constrained')
  for col,color in enumerate(['default','redBlock']):
   for method,marker in [('P','o'),('E','s')]:
    vals=[next(r for r in summary if r['model']==m and r['horizon']==h and r['color']==color and r['method']==method and r['pool']=='all32') for m in MODELS]
    for ax,key in [(axs[0,col],'spearman'),(axs[1,col],'top5_regret')]:
     y=np.array([r[key]['mean'] for r in vals]);lo=np.array([r[key]['low'] for r in vals]);hi=np.array([r[key]['high'] for r in vals]);ax.errorbar(np.arange(len(MODELS))+(.07 if method=='P' else -.07),y,yerr=[y-lo,hi-y],fmt=marker,label=method,capsize=3)
   axs[0,col].set_title(color);axs[0,col].set_ylabel('Spearman(cost, physical proxy)');axs[1,col].set_ylabel('Top-5 physical proxy regret')
   for ax in axs[:,col]:ax.set_xticks(range(len(MODELS)),MODELS);ax.grid(alpha=.2);ax.legend()
  fig.suptitle(f'H{h} = {5*h} simulator steps; all32 candidates, native stage0 cost\n95% start bootstrap intervals; N=15; frozen models; exploratory')
  fig.savefig(out/f'P1_ladder_h{h}.png',dpi=190);fig.savefig(out/f'P1_ladder_h{h}.pdf');plt.close(fig)
  fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
  for ax,color in zip(axs,['default','redBlock']):
   for label in ['P','C','R','E']:
    y=[next(r for r in summary if r['model']==m and r['horizon']==h and r['color']==color and r['method']==label and r['pool']=='all32')['regret']['mean'] for m in MODELS];ax.plot(MODELS,y,'o-',label=label)
   ax.set_title(color);ax.set_ylabel('Mean physical proxy regret');ax.grid(alpha=.2);ax.legend()
  fig.suptitle(f'H{h} oracle repairs: C=true center, R=true response, E=realized\nDiagnostic true-future interventions, not deployable improvements')
  fig.savefig(out/f'P1_oracle_h{h}.png',dpi=190);plt.close(fig)
 fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
 for row,h in enumerate([1,3]):
  for col,color in enumerate(['default','redBlock']):
   a=[r for r in data['decomposition'] if r['horizon']==h and r['color']==color and r['component']=='native_weighted'];ax=axs[row,col];bottom=np.zeros(len(MODELS))
   for key in ['center_error','response_error']:
    # Ratio of summed components to total observed action-relative energy: NOT fraction of state variance.
    values=np.array([sum(r[key] for r in a if r['model']==m)/sum(r['observed_response_energy'] for r in a if r['model']==m) for m in MODELS]);ax.bar(MODELS,values,bottom=bottom,label=key);bottom+=values
   ax.set_title(f'H{h}, {color}');ax.set_ylabel('Error / observed candidate response energy');ax.set_yscale('log');ax.legend(fontsize=8)
 fig.savefig(out/'P1_center_response.png',dpi=190);plt.close(fig)
 lines=[]
 for h in [1,3]:
  lines.append(f'\nH{h} red all32: model P_rho E_rho P_regret E_regret C_regret R_regret P_top5')
  for model in MODELS:
   ss={r['method']:r for r in summary if r['model']==model and r['horizon']==h and r['color']=='redBlock' and r['pool']=='all32'}
   lines.append(model+' '+' '.join(f'{ss[m][k]["mean"]:.4f}' for m,k in [('P','spearman'),('E','spearman'),('P','regret'),('E','regret'),('C','regret'),('R','regret'),('P','top5_regret')]))
 (ROOT/'P1_summary.txt').write_text('\n'.join(lines));print('\n'.join(lines));print(feasibility)
if __name__=='__main__':main()
