import json
from pathlib import Path
from p1 import ROOT,save,csvwrite
from summarize_p1 import ci

def main():
 a=json.loads((ROOT/'p1_rows.json').read_text());b=json.loads((ROOT/'p3_candidates/p1_rows.json').read_text());rows=a['ladder']+b['ladder'];out=[];contrasts=[]
 for pair in [('C4','C5'),('C6','C7'),('D6','D7')]:
  for h in [1,3]:
   for c in ['default','redBlock']:
    for pool in ['all32','exclude_exact_goal']:
     sets={}
     for m in pair:
      for method in ['P','E']:
       rr={r['start']:r for r in rows if (r['model'],r['horizon'],r['color'],r['pool'],r['method'])==(m,h,c,pool,method)};sets[(m,method)]=rr
       out.append(dict(pair=' -> '.join(pair),model=m,horizon=h,color=c,pool=pool,method=method,**{k:ci([r[k] for r in rr.values() if r[k] is not None]) for k in ['spearman','regret','top5_regret']}))
     for method in ['P','E']:
      x=sets[(pair[1],method)];y=sets[(pair[0],method)];assert set(x)==set(y)
      for k in ['spearman','regret','top5_regret']:
       vals=[x[s][k]-y[s][k] for s in sorted(x) if x[s][k] is not None and y[s][k] is not None];contrasts.append(dict(pair=' -> '.join(pair),horizon=h,color=c,pool=pool,method=method,metric=k,**ci(vals)))
 save(ROOT/'P3a_candidate_quality.json',dict(summary=out,paired_contrasts=contrasts,note='Same-loss pairs, same15starts/candidates. Residual addition is jointly trained encoder+predictor; observational comparison does NOT separate encoder geometry from predictor architecture.'))
 for x in contrasts:
  if x['horizon']==3 and x['color']=='redBlock' and x['pool']=='all32' and x['method']=='P' and x['metric']=='regret':print(x)
if __name__=='__main__':main()
