"""Independent rank audit and within-model cross-color subspace diagnostics."""
import argparse
import fcntl
import json
from pathlib import Path
import time
import numpy as np
from scripts.factorial16 import OUT,sha256
from scripts.adaptation_gain import save

SOURCE=OUT/'transition_subspaces'
DEST=OUT/'transition_subspace_audit'
IDS=('C4','C5','C6','C7','D4','D5','D6','D7')
KS=(1,4,8,16,32,64,128)


def independent_spectrum(x,center):
    x=np.asarray(x,dtype=np.float64)
    a=x-x.mean(0) if center else x
    # Independent eigensolver, rather than the production SVD helper.
    covariance=a.T@a/max(len(a)-1,1)
    eig=np.linalg.eigvalsh(covariance)[::-1].clip(0)
    # Remove numerical PSD noise to avoid inventing singular-value mass.
    eig[eig<eig[0]*np.finfo(float).eps*max(a.shape)] = 0
    def rank(w):
        if w.sum()<1e-20:return 0.
        p=w[w>0]/w.sum();return float(np.exp(-(p*np.log(p)).sum()))
    return dict(erank_covariance=rank(eig),erank_singular=rank(np.sqrt(eig)),
                centered_column_mean_max=float(abs(a.mean(0)).max()),
                covariance_eigenvalues=eig.tolist(),trace=float(eig.sum()))


def pca_basis(x):
    x=np.asarray(x,dtype=np.float64);_,s,vh=np.linalg.svd(x-x.mean(0),full_matrices=False)
    rank=int(np.sum(s>s[0]*1e-6)) if len(s) and s[0]>0 else 0
    return vh.T,s,rank


def principal_angles(u,v):
    cosine=np.linalg.svd(u.T@v,compute_uv=False).clip(0,1)
    degrees=np.degrees(np.arccos(cosine))
    return dict(angles_deg=degrees.tolist(),mean_angle_deg=float(degrees.mean()),max_angle_deg=float(degrees.max()),
                affinity_mean_cos_squared=float(np.square(cosine).mean()))


def paired_cosine(a,b):
    a=np.asarray(a,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    norms=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1);valid=norms>1e-12
    values=(a[valid]*b[valid]).sum(1)/norms[valid]
    values=values.clip(-1,1)
    return dict(n=len(a),n_valid=int(valid.sum()),n_zero_norm_excluded=int((~valid).sum()),
                mean=None if not len(values) else float(values.mean()),median=None if not len(values) else float(np.median(values)),
                valid_indices=np.flatnonzero(valid).tolist(),values=values.tolist())


def analyse_model(id):
    root=SOURCE/id;result=json.loads((root/'results.json').read_text());arrays=dict(np.load(root/'features.npz',allow_pickle=False));bases=dict(np.load(root/'pca.npz',allow_pickle=False))
    assert result['protocol']['name']=='transition-subspace-v2'
    ntrain=len(arrays['train_z']);nval=len(arrays['default_z']);d=arrays['train_z'].shape[1]
    assert (ntrain,nval,d)==(864,270,384),(ntrain,nval,d)
    for prefix,n,episodes in [('train',864,48),('default',270,15),('redBlock',270,15)]:
        assert len(np.unique(arrays[prefix+'_episode']))==episodes
        keys=np.column_stack((arrays[prefix+'_episode'],arrays[prefix+'_transition']))
        assert len(np.unique(keys,axis=0))==n
        assert set(arrays[prefix+'_transition'])==set(range(2,20))
        assert np.allclose(arrays[prefix+'_next_z']-arrays[prefix+'_z'],arrays[prefix+'_observed_delta'],atol=1e-7)
    for key in ['episode','transition','physical_state','physical_delta','actions','contact','moving','rotation']:
        assert np.array_equal(arrays['default_'+key],arrays['redBlock_'+key]),key
    u=bases['state_pca_basis'];assert np.max(abs(u.T@u-np.eye(d)))<1e-10
    assert np.allclose(bases['state_mean'],arrays['train_z'].astype(float).mean(0))
    checks=[]
    labels={'state':'z','observed_transition':'observed_delta','predicted_transition':'predicted_delta'}
    for color in ('default','redBlock'):
        for label,key in labels.items():
            x=arrays[color+'_'+key]
            for mode,center in [('centered',True),('uncentered',False)]:
                recalculated=independent_spectrum(x,center);saved=result['analysis']['colors'][color]['ranks'][label][mode]
                cov_diff=abs(recalculated['erank_covariance']-saved['erank_covariance'])
                singular_diff=abs(recalculated['erank_singular']-saved['erank_singular'])
                assert cov_diff<1e-5,(id,color,label,mode,cov_diff)
                assert singular_diff<.002,(id,color,label,mode,singular_diff)
                if center:assert recalculated['centered_column_mean_max']<1e-10
                checks.append(dict(color=color,kind=label,mode=mode,covariance_rank_difference=cov_diff,singular_rank_difference=singular_diff,independent=recalculated))
    alignment={}
    for label,key in labels.items():
        x=arrays['default_'+key];y=arrays['redBlock_'+key]
        a,sa,ra=pca_basis(x);b,sb,rb=pca_basis(y)
        angles=[]
        for k in KS:
            if k>min(ra,rb):angles.append(dict(k=k,supported=False,reason='above numerical sample rank'));continue
            def gap(s):return float((s[k-1]**2-s[k]**2)/max(s[k-1]**2,1e-20)) if k<len(s) else None
            angles.append(dict(k=k,supported=True,default_relative_eigengap=gap(sa),red_relative_eigengap=gap(sb),**principal_angles(a[:,:k],b[:,:k])))
        alignment[label]=dict(default_numerical_rank=ra,red_numerical_rank=rb,numerical_rank_threshold='singular > largest singular*1e-6',
            pca_fit='separate centered validation/default and validation/red; diagnostic only',principal_angles=angles,
            paired_raw_cosine=paired_cosine(x,y),paired_centered_cosine=paired_cosine(x-x.mean(0),y-y.mean(0)))
    cohort=np.column_stack((arrays['default_episode'],arrays['default_transition'])).astype(np.int64)
    import hashlib
    fingerprints=dict(val_pair_ids_sha256=hashlib.sha256(cohort.tobytes()).hexdigest(),
                      val_physical_delta_sha256=hashlib.sha256(arrays['default_physical_delta'].tobytes()).hexdigest())
    topk={color:[c for c in result['analysis']['colors'][color]['curves'] if c['k'] in (*KS,d)] for color in ('default','redBlock')}
    return dict(id=id,checkpoint_sha256=result['checkpoint_sha256'],features_sha256=sha256(root/'features.npz'),
                audit_passed=True,sample_counts=dict(train_windows=ntrain,val_windows_per_color=nval,train_trajectories=48,val_trajectories=15,
                feature_dimension=d,max_centered_validation_matrix_rank=min(nval-1,d),independent_samples_warning='18 correlated windows per trajectory; effective rank is not matrix rank'),
                cohort=fingerprints,rank_checks=checks,alignment=alignment,topk_physical_probes=topk,
                reference_ranks={c:result['analysis']['colors'][c]['ranks'] for c in ('default','redBlock')})


def report():
    import csv
    models={id:json.loads((DEST/id/'results.json').read_text()) for id in IDS if (DEST/id/'results.json').exists()}
    if models:
        reference=next(iter(models.values()))['cohort']
        assert all(x['cohort']==reference for x in models.values()),'Models do not share physical cohort'
    save(DEST/'results.json',dict(models=models,pending=[id for id in IDS if id not in models]))
    lines=['# Rank audit and cross color subspace alignment','',
           'Frozen epoch5; same48train and15val replays. Train864windows,val270/color;384features. Max centered empirical validation matrix rank269. Samples within a trajectory are correlated. Rank audit recomputes covariance eigenvalues independently of the original SVD. Primary erank uses normalized sigma²; singular-entropy and uncentered variants also checked.',
           '', 'Principal angles compare separate centered default/red VALIDATION PCA bases within each model. This is a diagnostic using red data,not the train-only PCA used for physical probes or planning. Small angles mean aligned spans,not equal trajectories; paired cosine is measured separately. Eigenvalue degeneracy can make small-k axes unstable. Full384-dimensional span angles are trivially zero and are not reported. No cross-model latent coordinate alignment is assumed.',
           '', '| Model | Audit | Observed transition paired cosine | Predicted transition paired cosine | Observed mean angle k32 | Observed affinity k32 |','|---|---|---:|---:|---:|---:|']
    rows=[]
    for id,m in models.items():
        a=m['alignment'];o=a['observed_transition'];p=a['predicted_transition'];v=next(x for x in o['principal_angles'] if x['k']==32)
        lines.append('| '+' | '.join([id,'PASS',f"{o['paired_raw_cosine']['mean']:.3f}",f"{p['paired_raw_cosine']['mean']:.3f}",f"{v['mean_angle_deg']:.2f}" if v['supported'] else 'unsupported',f"{v['affinity_mean_cos_squared']:.3f}" if v['supported'] else 'unsupported'])+' |')
        for color,curves in m['topk_physical_probes'].items():
            for c in curves:
                rows.append(dict(id=id,color=color,k=c['k'],R_observed=c['R_observed'],
                    observed_movement_rmse_px=c['observed_delta_readout']['block_displacement_rmse_px'],predicted_movement_rmse_px=c['predicted_delta_readout']['block_displacement_rmse_px'],
                    observed_rotation_mae_deg=c['observed_delta_readout']['block_rotation_mae_deg'],predicted_rotation_mae_deg=c['predicted_delta_readout']['block_rotation_mae_deg'],
                    observed_action_r2=c['observed_action_readout']['r2'],predicted_action_r2=c['predicted_action_readout']['r2'],
                    observed_contact_auroc=c['observed_contact_readout']['auroc'],predicted_contact_auroc=c['predicted_contact_readout']['auroc']))
    lines+=['','Pending: '+', '.join(id for id in IDS if id not in models),'',
           'Top-k physical probes: k1,4,8,16,32,64,128,full384 in topk_physical_probes.csv and per-model JSON. Same train-default PCA and ridge fits as protocolv2; common train RMS scaling,not per-axis whitening. Observed and predicted residuals are both next latent minus source latent,including direct predictors. They are not target-minus-prediction errors.',
           '', 'Low rank alone does not imply better control: C5 must be compared against C7 with physical errors. The near-null-axis whitening artifact from the initial diagnostic is documented and excluded; corrected common-scale readouts are used. Rank and R were unchanged by that correction.','']
    (DEST/'report.md').write_text('\n'.join(lines))
    if rows:
        with (DEST/'topk_physical_probes.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    if models:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,3,figsize=(14,7))
        for j,label in enumerate(('state','observed_transition','predicted_transition')):
            for i,color in enumerate(('default','redBlock')):
                ax=axes[i,j]
                for id,m in models.items():
                    s=np.array(m['reference_ranks'][color][label]['centered']['singular_values']);p=s*s/(s@s)
                    ax.semilogy(np.arange(1,len(p)+1),p.clip(1e-14),label=id)
                ax.set_title(color+' '+label);ax.set_xlabel('Spectrum index');ax.set_ylabel('Normalized covariance eigenvalue');ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(DEST/'state_transition_spectra.png',dpi=150);plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');args=p.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'.worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(DEST/'protocol.json',dict(name='rank-audit-alignment-v1',ids=list(IDS),k=list(KS),full_physical_probe=384,
            principal_angles_fit='paired validation only, descriptive',physical_pca_fit='train default only',cosine='raw and separately color-centered paired vectors',rank_recompute='covariance eigvalsh',covariance_rank_tolerance=1e-5,singular_rank_tolerance=.002))
        while True:
            pending=[]
            for id in IDS:
                src=SOURCE/id/'results.json'
                if not src.exists():pending.append(id);continue
                dest=DEST/id;done=dest/'results.json'
                if done.exists():continue
                save(DEST/'status.json',dict(state='running',model=id,updated_unix=time.time()))
                print('Auditing',id,flush=True);data=analyse_model(id);save(done,data);report()
            save(DEST/'status.json',dict(state='waiting_for_source_models' if pending else 'complete',pending=pending,updated_unix=time.time()));report()
            if not pending or not args.watch:return
            time.sleep(60)

if __name__=='__main__':
    try:main()
    except Exception as e:
        if not isinstance(e,BlockingIOError):save(DEST/'status.json',dict(state='failed',error=str(e),updated_unix=time.time()))
        raise
