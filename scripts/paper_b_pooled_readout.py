"""CPU-only grouped TRAIN-color readouts; protocol in pooled_readout/PROTOCOL.md."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '2'
from pathlib import Path
import hashlib,json,time
import numpy as np
import csv
def write_csv(path, rows):
    with path.open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
BASE=Path('/home/jinwoo/adajepa-visual-robustness/reports')
OUT=Path(__file__).resolve().parents[1]/'docs/research/paper_b_predictor_compatible/pooled_readout'
PRIVATE=BASE/'paper_b_pooled_readout_20261202'
COLORS=['default','blue','green']; REGIMES=['default','mixed','pooled']
LAM=10.**np.arange(-6,3)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def basis(x): return np.linalg.svd(x-x.mean(0),full_matrices=False)[2][:16].T
def ridge(x,y,v,scale):
    xm=x.mean(0);ym=y.mean(0);x=(x-xm)/scale;v=(v-xm)/scale
    eig,u=np.linalg.eigh(x.T@x/len(x));eig=np.maximum(eig,0)
    right=u.T@(x.T@(y-ym)/len(x));left=v@u
    return np.stack([left@(right/(eig[:,None]+lam))+ym for lam in LAM])
def samples(xs,y,ix,regime,assignment):
    if regime=='default':return xs[0][ix],y[ix]
    if regime=='mixed':return np.stack(xs,1)[ix,assignment[ix]],y[ix]
    return np.concatenate([x[ix] for x in xs]),np.tile(y[ix],(3,1))
def main():
    start=time.time();PRIVATE.mkdir(exist_ok=True)
    source=BASE/'color_wasserstein_20261202/manifest.json'
    sources=json.loads(source.read_text())['sources'];rows=[];choices=[];contrasts=[];errors={}
    manifest={'source_manifest_sha256':sha(source),'code_sha256':sha(__file__),'protocol_sha256':sha(OUT/'PROTOCOL.md'),'models':{},'lambdas':LAM.tolist()}
    reference={}
    for model in ['D0','D7','S7','C7']:
        src=sources[model];assert sha(src['path'])==src['sha256'];a=dict(np.load(src['path']))
        for split in ['train','val']:
            pair=a[f'{split}_default_pairs']
            if split not in reference:reference[split]=pair
            assert np.array_equal(reference[split],pair)
            for c in COLORS+(['redBlock'] if split=='val' else []):
                for key in ['pairs','state','physical_delta','actions']:
                    assert np.array_equal(a[f'{split}_{c}_{key}'],a[f'{split}_default_{key}'])
        ep=a['train_default_pairs'][:,0];vep=a['val_default_pairs'][:,0];n=len(ep)
        folds=np.array_split(np.random.default_rng(20261252).permutation(np.unique(ep)),3)
        assignment=np.arange(n)%3;np.random.default_rng(20261252).shuffle(assignment)
        z=a['train_default_z'].astype(float);u=basis(z)
        manifest['models'][model]={'source':src,'folds':[f.tolist() for f in folds],'assignment':assignment.tolist(),'train_pairs':a['train_default_pairs'].tolist(),'val_pairs':a['val_default_pairs'].tolist()}
        rng=np.random.default_rng(20261253);eps=np.unique(vep)
        boot=[np.concatenate([np.flatnonzero(vep==e) for e in rng.choice(eps,len(eps),replace=True)]) for _ in range(2000)]
        for task,groups in [('state',{'block_xy':[0,1],'rotation_sincos':[2,3]}),('delta',{'block_displacement':[0,1],'angular_displacement':[2],'action':list(range(3,13))})]:
            def target(split):
                st=a[f'{split}_default_state']
                return np.c_[st[:,:2],np.sin(st[:,2]),np.cos(st[:,2])] if task=='state' else np.c_[a[f'{split}_default_physical_delta'],a[f'{split}_default_actions']]
            def feat(split,c):
                x=a[f'{split}_{c}_z'].astype(float)
                return x if task=='state' else a[f'{split}_{c}_next'].astype(float)-x
            y=target('train');vy=target('val');xs=[feat('train',c) for c in COLORS]
            vs={c:feat('val',c) for c in COLORS+['redBlock']}
            cv={(r,b):[] for r in REGIMES for b in ['full','top16']}
            for held in folds:
                mask=np.isin(ep,held);fit=np.flatnonzero(~mask);test=np.flatnonzero(mask)
                assert not set(ep[fit])&set(ep[test])
                fu=basis(z[fit]);scale=max(np.sqrt(np.var(xs[0][fit],axis=0).mean()),1e-8);ys=y[fit].std(0).clip(1e-6)
                for band in ['full','top16']:
                    xx=xs if band=='full' else [x@fu for x in xs]
                    for reg in REGIMES:
                        x,yy=samples(xx,y,fit,reg,assignment)
                        pr=ridge(x,yy,xx[0][test],scale)
                        cv[reg,band].append(np.mean(((pr-y[test])/ys)**2,axis=1))
            scale=max(np.sqrt(np.var(xs[0],axis=0).mean()),1e-8)
            for band in ['full','top16']:
                xx=xs if band=='full' else [x@u for x in xs]
                vv=vs if band=='full' else {c:x@u for c,x in vs.items()}
                # Mean-loss regularization must be invariant to row duplication.
                p=ridge(xx[0],y,vv['default'],scale)
                p3=ridge(np.tile(xx[0],(3,1)),np.tile(y,(3,1)),vv['default'],scale)
                assert np.allclose(p,p3,rtol=1e-5,atol=1e-5)
                for reg in REGIMES:
                    x,yy=samples(xx,y,np.arange(n),reg,assignment);scores=np.mean(cv[reg,band],axis=0)
                    predictions={c:ridge(x,yy,v,scale) for c,v in vv.items()}
                    for target_name,ids in groups.items():
                        score=scores[:,ids].mean(1);ai=int(np.argmin(score))
                        choices.append(dict(model=model,task=task,target=target_name,band=band,regime=reg,lambda_value=LAM[ai],cv_scores=json.dumps(score.tolist())))
                        for c,pred in predictions.items():
                            err=np.mean((pred[ai][:,ids]-vy[:,ids])**2,axis=1)
                            key=(model,c,target_name,band,reg);errors[key]=err
                            baseline=np.mean((vy[:,ids]-y[:,ids].mean(0))**2)
                            rows.append(dict(model=model,color=c,target=target_name,band=band,regime=reg,rows=len(x),physical_windows=n,coordinate_rmse=np.sqrt(err.mean()),euclidean_rmse=np.sqrt(err.mean()*len(ids)),mse_vs_default_constant=err.mean()/baseline,lambda_value=LAM[ai]))
                for target_name,ids in groups.items():
                    for c in vv:
                        default=errors[model,c,target_name,band,'default']
                        for reg in ['mixed','pooled']:
                            err=errors[model,c,target_name,band,reg];factor=len(ids) if target_name in ['block_xy','block_displacement'] else 1
                            delta=lambda ix:np.sqrt(err[ix].mean()*factor)-np.sqrt(default[ix].mean()*factor)
                            ci=np.percentile([delta(ix) for ix in boot],[2.5,97.5])
                            contrasts.append(dict(model=model,color=c,target=target_name,band=band,regime=reg,rmse_difference=delta(np.arange(len(err))),ci_low=ci[0],ci_high=ci[1],metric='euclidean_rmse' if factor==2 else 'coordinate_rmse'))
        errors[model,'val_episode']=vep
        print(model,'complete',round(time.time()-start,1),flush=True)
    write_csv(OUT/'metrics.csv',rows)
    write_csv(OUT/'hyperparameters.csv',choices)
    write_csv(OUT/'paired_contrasts.csv',contrasts)
    np.savez_compressed(PRIVATE/'errors.npz',**{'__'.join(k):v for k,v in errors.items()})
    manifest.update(elapsed_seconds=time.time()-start,private_errors=str(PRIVATE/'errors.npz'),private_errors_sha256=sha(PRIVATE/'errors.npz'),row_duplication_check='passed',paired_identity_check='passed')
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()
