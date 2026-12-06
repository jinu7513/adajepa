"""Cache-only partial-modality oracle controls; original prediction is held fixed."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import csv,json,gzip
from pathlib import Path
import numpy as np
import analyze as a
P=Path(__file__).resolve().parent

def main():
 manifest=json.loads((P/'manifest.json').read_text());rows=[];gaps=[]
 for model in ('D7','S7','C7'):
  for h in (1,3):
   idx=np.arange(0 if h==1 else 1,32);ii,jj=np.triu_indices(len(idx),1)
   for color in ('default','redBlock'):
    for start in range(15):
     path=a.OLD/f'{model}_h{h}_start_{start:03d}_{color}.npz';assert a.sha(path)==manifest['hashes'][str(path)];z=dict(np.load(path));p,y,g=[z[k].astype(float) for k in ('p','y','g')]
     native=((p-g)**2).sum(1);assert np.allclose(native,z['native_P'],atol=1e-5,rtol=1e-5)
     true=((y-g)**2).sum(1)[idx];den=np.ptp(true);gapden=np.sqrt(np.mean((true[ii]-true[jj])**2))
     bank=a.BANK/f'full_h{h}/bank/start_{start:03d}.npz';assert a.sha(bank)==manifest['hashes'][str(bank)];b=dict(np.load(bank));da=b['end'][:,4]-b['goal_state'][4];phys=(((b['end'][:,:4]-b['goal_state'][:4])**2).sum(1)/400+(np.arctan2(np.sin(da),np.cos(da))/(np.pi/9))**2)[idx]
     base=dict(model=model,horizon=h,color=color,start=start)
     pred=native[idx];diff=(pred-true);gaps.append(base|dict(pairwise_cost_gap_nrmse=float(np.sqrt(np.mean((diff[ii]-diff[jj])**2))/gapden),true_pairwise_cost_rms=float(gapden),native_D_physical_regret1=float(a.elite(true,1)@phys-phys.min()),native_D_physical_regret5=float(a.elite(true,5)@phys-a.elite(phys,5)@phys)))
     for control,sl,other in [('visual_repair_predicted_proprio',slice(0,384),slice(384,None)),('proprio_repair_predicted_visual',slice(384,None),slice(0,384))]:
      fixed=((p[:,other]-g[:,other])**2).sum(1)
      for ref in [-1]+list(range(32)):
       cs,_,_=a.factorial(p[:,sl],y[:,sl],g[:,sl],ref)
       for method,cost in cs.items():
        c=(cost+fixed)[idx];assert method!='A' or np.allclose(c,pred,atol=1e-10)
        rr=base|dict(control=control,reference=ref,method=method,**a.ranking(c,true))
        for k in (1,5):
         rr[f'native_regret{k}_normalized']=float((a.elite(c,k)@true-a.elite(true,k)@true)/den)
         rr[f'physical_regret{k}']=float(a.elite(c,k)@phys-a.elite(phys,k)@phys)
        rows.append(rr)
 with gzip.open(P/'modality_per_reference.csv.gz','wt') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 a.write('full_cost_gap_per_start.csv',gaps)
 summary=[];rng=np.random.default_rng(20261206);boot=rng.integers(0,15,(10000,15))
 from collections import defaultdict
 for group in ('reference0','reference_average','centroid'):
  selected=[r for r in rows if (r['reference']==0 if group=='reference0' else r['reference']==-1 if group=='centroid' else r['reference']>=0 and (r['horizon']==1 or r['reference']!=0))];groups=defaultdict(list)
  for r in selected:groups[tuple(r[k] for k in ('model','horizon','color','control','method','start'))].append(r)
  for keys in sorted({k[:5] for k in groups}):
   for metric in ('native_regret1_normalized','native_regret5_normalized','physical_regret1','physical_regret5','inversion'):
    v=np.array([np.mean([r[metric] for r in groups[keys+(s,)]]) for s in range(15)]);ci=np.quantile(v[boot].mean(1),[.025,.975]);summary.append(dict(zip(('model','horizon','color','control','method'),keys))|dict(reference_group=group,metric=metric,mean=float(v.mean()),low=float(ci[0]),high=float(ci[1])))
 a.write('modality_summary.csv',summary)
 (P/'modality_validation.json').write_text(json.dumps(dict(cache_checks=180,physical_bank_checks=180,references=33,controls=2,rows=len(rows),A_equals_original_full_native=True,D_partial_is_not_full_oracle=True,code_sha256=a.sha(__file__),bootstrap_unit='15starts after within-start reference averaging',inference_or_deployment=False),indent=2)+'\n')
 print('Completed',len(rows),'partial-modality rows')
if __name__=='__main__':main()
