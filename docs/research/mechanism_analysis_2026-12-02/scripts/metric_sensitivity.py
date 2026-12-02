"""Auxiliary metric/component tests, explicitly separate from native primary ladder."""
import json
from pathlib import Path
import numpy as np
from p1 import ROOT,OUT,MODELS,wrap,rank_metrics,csvwrite,save
from summarize_p1 import ci

def main():
 rows=[]
 for h in [1,3]:
  for path in sorted((OUT/f'transition_geometry_followup/20261201_v2/full_h{h}/bank').glob('start_*.npz')):
   b=np.load(path);end=b['end'];goal=b['goal_state'];pos=np.square(end[:,:4]-goal[:4]);ang=np.square(wrap(end[:,4]-goal[4])/(np.pi/9));true={'native_threshold_proxy':pos.sum(1)/400+ang,'block_only_proxy':pos[:,2:4].sum(1)/400+ang};success=(np.sqrt(pos.sum(1))<20)&(np.sqrt(ang)<1);dist=np.linalg.norm(end-goal,axis=1)
   for m in MODELS:
    for c in ['default','redBlock']:
     a=np.load(ROOT/'cache'/f'{m}_h{h}_{path.stem}_{c}.npz');nv=int(a['nv'])
     for method in ['p','y']:
      d=np.square(a[method]-a['g']);costs={'native':d.sum(1),'visual_only':d[:,:nv].sum(1),'proprio_only':d[:,nv:].sum(1)}
      for costname,cost in costs.items():
       for truth,t in true.items():
        for pool,mask in [('all32',np.ones(32,bool)),('exclude_exact_goal',true['native_threshold_proxy']>1e-10)]:
         rows.append(dict(model=m,horizon=h,color=c,start=path.stem,method={'p':'P','y':'E'}[method],cost=costname,physical_metric=truth,pool=pool,**rank_metrics(cost[mask],t[mask],success[mask],dist[mask])))
 csvwrite(ROOT/'P1_auxiliary_metric_sensitivity.csv',rows);summary=[]
 for m in MODELS:
  for h in [1,3]:
   for c in ['default','redBlock']:
    for method in ['P','E']:
     for cost in ['native','visual_only','proprio_only']:
      for truth in ['native_threshold_proxy','block_only_proxy']:
       for pool in ['all32','exclude_exact_goal']:
        rr=[r for r in rows if (r['model'],r['horizon'],r['color'],r['method'],r['cost'],r['physical_metric'],r['pool'])==(m,h,c,method,cost,truth,pool)];summary.append(dict(model=m,horizon=h,color=c,method=method,cost=cost,physical_metric=truth,pool=pool,**{k:ci([r[k] for r in rr if r[k] is not None]) for k in ['spearman','regret','top5_regret']}))
 save(ROOT/'P1_auxiliary_metric_summary.json',dict(note='Visual-only/proprio-only replace native objective; block-only proxy changes physical score. Auxiliary sensitivity ONLY, never native deployment equivalence.',summary=summary))
 for m in ['S0','C7','D7','S7']:
  for cost in ['native','visual_only','proprio_only']:
   r=next(r for r in summary if r['model']==m and r['horizon']==3 and r['color']=='redBlock' and r['method']=='P' and r['cost']==cost and r['physical_metric']=='native_threshold_proxy' and r['pool']=='exclude_exact_goal');print(m,cost,{k:r[k]['mean'] for k in ['spearman','regret']})
if __name__=='__main__':main()
