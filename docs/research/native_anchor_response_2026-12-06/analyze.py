import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import json,csv,hashlib
import numpy as np
from scipy.stats import spearmanr
P=Path(__file__).resolve().parent;D=P.parent
OLD=Path('/home/jinwoo/adajepa-visual-robustness/reports/mechanism_analysis_20261202_v1/cache')
BANK=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/transition_geometry_followup/20261201_v2')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(f,rows):
 with (P/f).open('w') as out:
  w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def elite(c,k):
 tol=1e-10*max(1.,np.max(abs(c)));cut=np.sort(c)[k-1];below=c<cut-tol;ties=abs(c-cut)<=tol;w=below.astype(float);w[ties]=(k-below.sum())/ties.sum();return w/k

def ranking(c,t):
 i,j=np.triu_indices(len(t),1);dt=t[i]-t[j];dc=c[i]-c[j];valid=abs(dt)>1e-10*max(1.,np.max(abs(t)));tie=abs(dc)<=1e-10*max(1.,np.max(abs(c)))
 return dict(inversion=float(np.mean((dc[valid]*dt[valid]<0)&~tie[valid])) if valid.any() else np.nan,disagreement=float(np.mean(np.where(tie[valid],.5,dc[valid]*dt[valid]<0))) if valid.any() else np.nan,strict_pairs=int(valid.sum()))

def factorial(p,y,g,ref):
 pc=p.mean(0) if ref==-1 else p[ref];yc=y.mean(0) if ref==-1 else y[ref]
 q=p-pc;r=y-yc;e=pc-yc
 hs=dict(A=p,B=yc+q,C=pc+r,D=y);cost={k:((a-g)**2).sum(1) for k,a in hs.items()}
 parts=dict(anchor=2*r@e,response=cost['B']-cost['D'],interaction=2*(q-r)@e)
 center=lambda x:x-x.mean()
 assert np.allclose(center(cost['A']-cost['D']),center(sum(parts.values())),atol=1e-8,rtol=1e-8)
 return cost,parts,float(np.linalg.norm(e))

def geometry(v,w):
 den=np.linalg.norm(v)*np.linalg.norm(w)
 return dict(cosine=float(v@w/den) if den>1e-20 else np.nan,norm_ratio=float(np.linalg.norm(w)/np.linalg.norm(v)) if np.linalg.norm(v)>1e-20 else np.nan,symmetric_error=float(np.sum((v-w)**2)/(.5*(v@v+w@w))) if v@v+w@w>1e-20 else np.nan)

def main():
 manifest=json.loads((D/'subspace_geometry_followup_2026-12-02/subspace_manifest.json').read_text());sources=json.loads((D/'color_wasserstein_2026-12-02/manifest.json').read_text())['sources'];hashes={};rows=[];geo=[];decomp=[];maxparity=0
 for model in ('D7','S7','C7'):
  src=sources[model];assert sha(src['path'])==src['sha256'];hashes[src['path']]=src['sha256']
  a=np.load(src['path']);xs=[a[f'train_{c}_z'].astype(float) for c in ('default','blue','green')];scale=max(float(np.sqrt(np.mean((xs[0]-xs[0].mean(0))**2))),1e-6);X=np.concatenate(xs);Y=np.tile(xs[0],(3,1));XX=(X-X.mean(0))/scale
  W=np.linalg.solve(XX.T@XX+np.eye(384),XX.T@(Y-Y.mean(0)))/scale
  for h in (1,3):
   idx=np.arange(0 if h==1 else 1,32)
   for s in range(15):
    path=BANK/f'full_h{h}/bank/start_{s:03d}.npz';assert sha(path)==manifest['hashes'][str(path)];hashes[str(path)]=sha(path)
    with np.load(path) as a:b={k:a[k] for k in ('end','goal_state','start','full_start','history_states')}
    assert np.array_equal(b['full_start'],np.broadcast_to(b['full_start'][0],b['full_start'].shape))
    da=b['end'][:,4]-b['goal_state'][4];physical=((b['end'][:,:4]-b['goal_state'][:4])**2).sum(1)/400+(np.arctan2(np.sin(da),np.cos(da))/(np.pi/9))**2
    both={}
    for color in ('default','redBlock'):
     path=OLD/f'{model}_h{h}_start_{s:03d}_{color}.npz';digest=sha(path);assert digest==manifest['hashes'][str(path)];hashes[str(path)]=digest;a=dict(np.load(path));both[color]=a
     assert int(a['nv'])==384 and a['p'].shape==(32,394)
     assert np.allclose(a['g'],a['g'][0]) and np.allclose(a['source'],a['source'][0])
     native=((a['p']-a['g'])**2).sum(1);maxparity=max(maxparity,float(np.max(abs(native-a['native_P']))));assert np.allclose(native,a['native_P'],rtol=1e-5,atol=1e-5)
     if h==3:assert np.allclose(a['y'][0],a['g'][0],rtol=1e-5,atol=1e-5)
     for component,sl in [('visual',slice(0,384)),('proprio',slice(384,None)),('full',slice(None))]:
      p,y,g=[a[k][:,sl].astype(float) for k in ('p','y','g')];ii,jj=np.triu_indices(len(idx),1)
      for ref in [-1]+list(range(32)):
       cs,parts,anchor=factorial(p,y,g,ref);true=cs['D'][idx];range_=np.ptp(true);pairden=np.sqrt(np.mean((true[ii]-true[jj])**2));base=dict(model=model,horizon=h,color=color,start=s,component=component,reference=ref)
       d=base|dict(anchor_weighted_norm=anchor,anchor_raw_coordinate_rms=anchor if component!='full' else np.nan)
       # For visual/proprio the weighted norm equals raw per-coordinate RMS.
       for key,v in parts.items():
        diff=v[idx][ii]-v[idx][jj];d[key+'_pair_rms_normalized']=float(np.sqrt(np.mean(diff**2))/pairden) if pairden>1e-12 else np.nan
       decomp.append(d)
       for method,cost in cs.items():
        c=cost[idx];r=base|dict(method=method,**ranking(c,true))
        for k in (1,5):
         w=elite(c,k);oracle=elite(true,k);r[f'native_regret{k}_normalized']=float((w@true-oracle@true)/range_) if range_>1e-12 else np.nan
         t=physical[idx];r[f'physical_regret{k}']=float(w@t-elite(t,k)@t)
        if method=='D':assert abs(r['native_regret1_normalized'])<1e-10
        rows.append(r)
    v=[both[c]['g'][0,:384]-both[c]['source'][0,:384] for c in ('default','redBlock')]
    for transform,vv in [('raw',v),('train_canonical_projection',[x@W for x in v])]:
     costs=[((both[c]['y'][:,:384]-both[c]['g'][:,:384])@(np.eye(384) if transform=='raw' else W))**2 for c in ('default','redBlock')];costs=[x.sum(1)[idx] for x in costs]
     geo.append(dict(model=model,horizon=h,start=s,transform=transform,**geometry(*vv),cost_spearman=float(spearmanr(*costs).statistic),cost_order_disagreement=ranking(costs[1],costs[0])['disagreement']))
 write('per_reference.csv',rows);write('pairwise_terms.csv',decomp);write('goal_geometry.csv',geo)
 # Reference-averaged units preserve15 independent starts. No pseudo-replication.
 summaries=[];contrasts=[];rng=np.random.default_rng(20261206);boot=rng.integers(0,15,(10000,15))
 from collections import defaultdict
 metrics=['native_regret1_normalized','native_regret5_normalized','physical_regret1','physical_regret5','inversion','disagreement']
 for label in ('reference0','reference_average','centroid'):
  selected=[r for r in rows if (r['reference']==0 if label=='reference0' else r['reference']==-1 if label=='centroid' else r['reference']>=0 and (r['horizon']==1 or r['reference']!=0))]
  groups=defaultdict(list)
  for r in selected:groups[tuple(r[k] for k in ['model','horizon','color','component','method','start'])].append(r)
  starts={key:{metric:float(np.nanmean([r[metric] for r in rr])) for metric in metrics} for key,rr in groups.items()}
  prefixes=sorted({key[:4] for key in starts})
  for prefix in prefixes:
   arrays={method:{metric:np.array([starts[prefix+(method,s)][metric] for s in range(15)]) for metric in metrics} for method in 'ABCD'}
   for method in 'ABCD':
    for metric in metrics:
     values=arrays[method][metric];ci=np.nanquantile(np.nanmean(values[boot],axis=1),[.025,.975]);summaries.append(dict(zip(['model','horizon','color','component'],prefix))|dict(method=method,reference_group=label,metric=metric,mean=float(np.nanmean(values)),low=float(ci[0]),high=float(ci[1])))
   for metric in metrics[:4]:
    av,bv,cv,dv=[arrays[k][metric] for k in 'ABCD']
    for contrast,values in [('B_minus_A',bv-av),('C_minus_A',cv-av),('interaction',av-bv-cv+dv)]:
     ci=np.quantile(values[boot].mean(1),[.025,.975]);contrasts.append(dict(zip(['model','horizon','color','component'],prefix))|dict(reference_group=label,metric=metric,contrast=contrast,mean=float(values.mean()),low=float(ci[0]),high=float(ci[1])))
 write('summary.csv',summaries);write('paired_contrasts.csv',contrasts)
 import gzip,shutil
 for f in ('per_reference.csv','pairwise_terms.csv'):
  with (P/f).open('rb') as src,gzip.open(P/(f+'.gz'),'wb') as dst:shutil.copyfileobj(src,dst)
  (P/f).unlink()
 (P/'manifest.json').write_text(json.dumps(dict(scope='Joint seed0 epoch5,180 hashed endpoints,30 banks; no inference/training/deployment',hashes=hashes,checkpoints={k:manifest['checkpoints'][k] for k in ('D7','S7','C7')},native_cost_parity_max_abs=maxparity,code_sha256=sha(__file__),bootstrap_seed=20261206,bootstrap_draws=10000),indent=2)+'\n')
 print('Complete',len(rows),'factorial rows',len(decomp),'reference decompositions')
if __name__=='__main__':main()
