"""Disjoint-trajectory diagnostic oracle on cached frozen predictions; CPU only."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import argparse,json
from pathlib import Path
import numpy as np
from paper_b_frozen_mechanism import sha,dump,csvwrite,physical_terms

def fit(x,y):
    mean=x.mean(0);scale=max(np.sqrt(np.mean((x-mean)**2)),1e-6);z=(x-mean)/scale;bias=y.mean(0);coef=np.linalg.solve(z.T@z+np.eye(x.shape[1]),z.T@(y-bias))
    return dict(mean=mean,scale=scale,bias=np.r_[0.,0.,bias],coef=np.c_[np.zeros((len(mean),2)),coef])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-root',type=Path,required=True);p.add_argument('--private-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    if a.dry_run:print('6 calibration fits (2 encoders ×3 folds) per color; cached predictions only; oracle, no GPU');return
    audit=json.loads((a.output_root/'audit.json').read_text());rows=[];contrasts=[];manifest={'script_sha256':sha(__file__),'protocol_sha256':sha(a.output_root/'ORACLE_PROTOCOL.md'),'fold_seed':20261263,'models':{}}
    for encoder in ['C6','C7']:
        data={c:dict(np.load(a.input_root/'cache'/f'{encoder}_val_{c}.npz')) for c in ['default','redBlock']};ep=data['default']['pairs'][:,0];eps=np.unique(ep);folds=np.array_split(np.random.default_rng(20261263).permutation(eps),3);manifest['models'][encoder]={'test_folds':[f.tolist() for f in folds],'calibration_counts':[]}
        for fit_color,eval_color in [('default','default'),('default','redBlock'),('redBlock','redBlock')]:
            protocol=fit_color+'_to_'+eval_color;results={};d=data[eval_color];actual=d['z'][:,3,:384].astype(float);truth=d['states'][:,3,2:4]
            for mode in ['direct','residual']:
                for seed in range(3):
                    path=a.private_root/f'{encoder}_{mode}_seed{seed}_{eval_color}.npz';pred=np.load(path)['pred'][:,-1,:384].astype(float);terms={k:np.empty(len(ep)) for k in ['weighted_sq','floor_sq','cross','physical_sq']}
                    for fold in folds:
                        test=np.isin(ep,fold);train=~test;assert not set(ep[test])&set(ep[train]);x=data[fit_color]['z'][train,3,:384].astype(float);y=data[fit_color]['states'][train,3,2:4];probe=fit(x,y)
                        t,_=physical_terms(pred[test]-actual[test],actual[test],truth[test],probe)
                        for k in terms:terms[k][test]=t[k]
                        if mode=='direct' and seed==0:manifest['models'][encoder]['calibration_counts'].append({'protocol':protocol,'train_windows':int(train.sum()),'test_windows':int(test.sum()),'train_trajectories':len(np.unique(ep[train])),'test_trajectories':len(fold)})
                    np.testing.assert_allclose(terms['physical_sq'],terms['floor_sq']+terms['weighted_sq']+terms['cross'],atol=1e-8)
                    results[mode,seed]=terms
                    rows.append(dict(encoder=encoder,mode=mode,seed=seed,protocol=protocol,weighted_mse=terms['weighted_sq'].mean(),floor_mse=terms['floor_sq'].mean(),cross_term=terms['cross'].mean(),physical_mse=terms['physical_sq'].mean(),physical_rmse=np.sqrt(terms['physical_sq'].mean()),floor_rmse=np.sqrt(terms['floor_sq'].mean())))
            rng=np.random.default_rng(20261261);boot=[np.concatenate([np.flatnonzero(ep==e) for e in rng.choice(eps,len(eps),replace=True)]) for _ in range(2000)]
            for seed in range(3):
                for k in results['direct',seed]:
                    d0=results['direct',seed][k];r=results['residual',seed][k];delta=r-d0;lo,hi=np.percentile([delta[ix].mean() for ix in boot],[2.5,97.5]);contrasts.append(dict(encoder=encoder,seed=seed,protocol=protocol,metric=k,difference=delta.mean(),ci_low=lo,ci_high=hi))
    csvwrite(a.output_root/'oracle_results.csv',rows);csvwrite(a.output_root/'oracle_contrasts.csv',contrasts);dump(a.output_root/'oracle_manifest.json',manifest)
if __name__=='__main__':main()
