"""Frozen checkpoint ranks, state-PCA transition energy, and physical probes.

Uses the same saved physical replays/contact labels for every model. No adaptive
updates, model training, replanning, validation fitting, or red fitting.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from plan import load_model
from scripts.factorial16 import OUT, sha256
from scripts.adaptation_gain import save
from scripts.diagnose_c7_contact import encode_trace

DEST=OUT/'transition_subspaces'
REPLAYS=OUT/'C7/contact_diagnostics/replays'
IDS=('C6','C7','C4','C5','D6','D7','D4','D5')
KS=(1,2,4,8,16,32,64,128,256,384)


def spectral_rank(x,center=True):
    x=np.asarray(x,dtype=np.float64)
    mean=x.mean(0)
    a=x-mean if center else x
    s=np.linalg.svd(a,compute_uv=False)
    power=s*s;energy=float(power.sum())
    def entropy_rank(weights):
        total=weights.sum()
        if total<=1e-20:return 0.
        p=weights[weights>0]/total
        p=p[p>0]  # Normalization can underflow tiny positive weights to zero.
        return float(np.exp(-(p*np.log(p)).sum()))
    return dict(n=len(x),dimension=x.shape[1],centered=center,
                erank_covariance=entropy_rank(power),erank_singular=entropy_rank(s),
                energy_per_sample=energy/len(x),mean_norm=float(np.linalg.norm(mean)),
                singular_values=s.tolist())


def fit_pca(x):
    x=np.asarray(x,dtype=np.float64);mean=x.mean(0)
    _,s,vh=np.linalg.svd(x-mean,full_matrices=False)
    return mean,vh.T,s*s


def energy_ratio(delta,basis,k):
    # E||U^T delta||² / E||delta||²; do not center delta or subtract state mean.
    delta=np.asarray(delta,dtype=np.float64)
    denominator=float(np.square(delta).sum())
    return None if denominator<=1e-20 else float(np.square(delta@basis[:,:k]).sum()/denominator)


def fit_ridge(x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    if y.ndim==1:y=y[:,None]
    # A common scale retains PCA variance ordering. Per-axis whitening would
    # amplify numerical-null encoder directions on off-manifold predictions.
    mean=x.mean(0);scale=max(float(np.sqrt(np.square(x-mean).mean())),1e-6);bias=y.mean(0)
    standardized=(x-mean)/scale
    weights=np.linalg.solve(standardized.T@standardized+np.eye(x.shape[1]),standardized.T@(y-bias))
    return mean,scale,bias,weights


def predict_ridge(x,fit):
    mean,scale,bias,w=fit
    return ((x-mean)/scale)@w+bias


def rotation_error(pred,true):
    error=pred-true
    return float(np.mean(np.abs(np.arctan2(np.sin(error),np.cos(error))))*180/np.pi)


def physical_metrics(pred,true):
    return dict(block_displacement_rmse_px=float(np.sqrt(np.mean(np.square(pred[:,:2]-true[:,:2]).sum(1)))),
                block_rotation_mae_deg=rotation_error(pred[:,2],true[:,2]))


def action_metrics(pred,true):
    mse=float(np.square(pred-true).mean());den=float(np.square(true-true.mean(0)).sum())
    return dict(normalized_action_rmse=float(np.sqrt(mse)),r2=None if den<=1e-20 else float(1-np.square(pred-true).sum()/den))


def contact_metrics(score,true):
    labels=np.asarray(true,dtype=bool);score=np.asarray(score).reshape(-1)
    if len(np.unique(labels))<2:return dict(auroc=None,balanced_accuracy=None)
    return dict(auroc=float(roc_auc_score(labels,score)),balanced_accuracy=float(balanced_accuracy_score(labels,score>=.5)))


@torch.no_grad()
def extract(model,transform,paths,color,device):
    accum={key:[] for key in ('z','next_z','observed_delta','predicted_delta','physical_delta','physical_state','actions','contact','moving','rotation','episode','transition','phase')}
    for i,path in enumerate(paths):
        trace=dict(np.load(path,allow_pickle=False))
        item=encode_trace(model,transform,trace,color,device)
        z=item['z'];features=item['features'];states=item['state'].numpy();n=item['actions'].shape[1]
        indices=list(range(2,n))  # three observed frames at every forecast origin
        histories=torch.cat([z[:,t-2:t+1] for t in indices],dim=0)
        predicted=model.visual_only(model.predict(histories))[:,-1].mean(1).float().cpu().numpy()
        source=features[indices].numpy();target=features[np.array(indices)+1].numpy()
        dx=states[np.array(indices)+1,2:4]-states[indices,2:4]
        da=states[np.array(indices)+1,4]-states[indices,4];da=np.arctan2(np.sin(da),np.cos(da))
        values=dict(z=source,next_z=target,observed_delta=target-source,predicted_delta=predicted-source,
                    physical_delta=np.column_stack((dx,da)),physical_state=states[indices,2:5],
                    actions=item['actions'][0,indices].numpy(),contact=item['contact'][indices],
                    moving=(np.linalg.norm(dx,axis=1)>=2)|(np.abs(da)>=.02),rotation=np.abs(da)>=.02,
                    episode=np.full(len(indices),int(trace['episode'])),transition=np.asarray(indices),
                    phase=np.asarray(item['phase'])[indices])
        for key,value in values.items():accum[key].append(value)
        print(f'encoded {color} {path.name} {i+1}/{len(paths)}',flush=True)
    return {k:np.concatenate(v) for k,v in accum.items()}


def analyse(train,validation):
    mean,basis,power=fit_pca(train['z']);_,delta_basis,_=fit_pca(train['observed_delta'])
    ks=[k for k in KS if k<=basis.shape[1]]
    if basis.shape[1] not in ks:ks.append(basis.shape[1])
    colors={}
    # Train on the exact same default-color physical data for every D/C model.
    for color,data in validation.items():
        ranks={}
        for label,key in [('state','z'),('observed_transition','observed_delta'),('predicted_transition','predicted_delta')]:
            ranks[label]=dict(centered=spectral_rank(data[key]),uncentered=spectral_rank(data[key],False))
        masks=dict(all=np.ones(len(data['z']),dtype=bool),moving=data['moving'],nearly_stationary=~data['moving'],
                   rotating=data['rotation'],contact=data['contact'],no_contact=~data['contact'])
        groups={}
        for label,mask in masks.items():
            if not mask.any():continue
            groups[label]=dict(n=int(mask.sum()),episodes=len(np.unique(data['episode'][mask])),
                observed_transition_rank=spectral_rank(data['observed_delta'][mask]),
                predicted_transition_rank=spectral_rank(data['predicted_delta'][mask]),
                R=[dict(k=k,observed=energy_ratio(data['observed_delta'][mask],basis,k),
                        predicted=energy_ratio(data['predicted_delta'][mask],basis,k)) for k in ks])
        curves=[]
        for k in ks:
            u=basis[:,:k]
            xd=train['observed_delta']@u;obs=data['observed_delta']@u;pred=data['predicted_delta']@u
            pf=fit_ridge(xd,train['physical_delta']);af=fit_ridge(xd,train['actions']);cf=fit_ridge(xd,train['contact'].astype(float))
            phys_observed=predict_ridge(obs,pf);phys_predicted=predict_ridge(pred,pf)
            # Current-state readout separately checks state information in top state PCs.
            state_target=np.column_stack((train['physical_state'][:,:2],np.sin(train['physical_state'][:,2]),np.cos(train['physical_state'][:,2])))
            sf=fit_ridge((train['z']-mean)@u,state_target)
            decoded=predict_ridge((data['z']-mean)@u,sf)
            state_metrics=dict(block_position_rmse_px=float(np.sqrt(np.square(decoded[:,:2]-data['physical_state'][:,:2]).sum(1).mean())),
                               block_angle_mae_deg=rotation_error(np.arctan2(decoded[:,2],decoded[:,3]),data['physical_state'][:,2]))
            curves.append(dict(k=k,training_state_variance_fraction=float(power[:k].sum()/power.sum()),
                R_observed=energy_ratio(data['observed_delta'],basis,k),R_predicted=energy_ratio(data['predicted_delta'],basis,k),
                R_observed_transition_pca=energy_ratio(data['observed_delta'],delta_basis,k),
                state_readout=state_metrics,observed_delta_readout=physical_metrics(phys_observed,data['physical_delta']),
                predicted_delta_readout=physical_metrics(phys_predicted,data['physical_delta']),
                observed_action_readout=action_metrics(predict_ridge(obs,af),data['actions']),
                predicted_action_readout=action_metrics(predict_ridge(pred,af),data['actions']),
                observed_contact_readout=contact_metrics(predict_ridge(obs,cf),data['contact']),
                predicted_contact_readout=contact_metrics(predict_ridge(pred,cf),data['contact']),
                predicted_physical_by_group={label:dict(n=int(mask.sum()),**physical_metrics(phys_predicted[mask],data['physical_delta'][mask])) for label,mask in masks.items() if mask.any()}))
        zero=np.zeros_like(data['physical_delta'])
        colors[color]=dict(n=len(data['z']),episodes=len(np.unique(data['episode'])),contact_fraction=float(data['contact'].mean()),
            ranks=ranks,groups=groups,curves=curves,persistence_physical=physical_metrics(zero,data['physical_delta']),
            latent_prediction_mse=float(np.square(data['predicted_delta']-data['observed_delta']).mean()),
            raw_transition_energy=float(np.square(data['observed_delta']).sum(1).mean()))
    return dict(train=dict(n=len(train['z']),episodes=len(np.unique(train['episode'])),color='default',
                           ranks={key:spectral_rank(train[key]) for key in ['z','observed_delta','predicted_delta']}),
                colors=colors),dict(state_mean=mean,state_pca_basis=basis,state_pca_power=power,observed_transition_pca_basis=delta_basis)


def report():
    results={}
    for id in IDS:
        p=DEST/id/'results.json'
        if p.exists():results[id]=json.loads(p.read_text())
    save(DEST/'results.json',dict(models=results,pending=[id for id in IDS if id not in results]))
    lines=['# State and transition rank diagnostics','',
           'Frozen epoch5; no adaptive updates or planning changes. Same train48/val15 physical replays with real pusher-block contact labels for every model. State PCA and ridge probes fit ONLY on default-color train replay. Default/red validation uses paired trajectories. All physical RMSE values are Euclidean displacement RMSE in pixels, not coordinate-averaged RMSE.',
           '', 'Primary rank: exp(entropy of normalized squared singular values of the centered sample matrix)), matching prior covariance-rank convention. Also report singular-value entropy rank and uncentered ranks in JSON. Zero-energy matrices return rank0. Low rank is not sufficient evidence of useful dynamics.',
           '', '| Model | Color | State rank | Observed delta rank | Predicted delta rank | R(16) | Predicted movement RMSE full PCs | Predicted rotation MAE deg |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for id,data in results.items():
        for color,c in data['analysis']['colors'].items():
            rk=c['ranks'];last=c['curves'][-1];r16=next(x for x in c['curves'] if x['k']==16)['R_observed']
            vals=[id,color]+[f"{rk[label]['centered']['erank_covariance']:.2f}" for label in ['state','observed_transition','predicted_transition']]
            vals += ['undefined' if r16 is None else f'{r16:.3f}',f"{last['predicted_delta_readout']['block_displacement_rmse_px']:.2f}",f"{last['predicted_delta_readout']['block_rotation_mae_deg']:.2f}"]
            lines.append('| '+' | '.join(vals)+' |')
    lines+=['','Pending: '+', '.join(id for id in IDS if id not in results),'',
            'R(k) is the ratio of summed raw delta projection energies to summed raw delta energies, not the mean of per-sample ratios. Delta is not centered for R(k). State PCA is centered and fitted on train default only; red neither fits PCA nor readouts. Ridge uses a single train RMS feature scale, not per-PC whitening, so numerical-null axes are not magnified. Validation rank is descriptive and does not tune models. Full spectra,mean drift,norm energy,transition-PCA comparison,subgroup ranks and action/contact/physical readout curves are in per-model JSON and NPZ.',
            '', 'Contact probes use whether any actual pusher-block contact occurs in the next5-control chunk. Observed-delta probes see the resulting transition and are descriptive decoders, not causal contact forecasts. Predicted-delta probes use only the preceding3 frames and current prescribed action. Ridge lambda1 and default-color training are fixed for every model. Action readout is in normalized10D action units; no claim of causal action effects without counterfactual rollouts. Neighbouring windows are correlated; no independent-frame significance claim. These replay-based ranks should not be directly compared numerically to earlier differently sampled probes. No top-PC planning is run here.','']
    (DEST/'report.md').write_text('\n'.join(lines))
    if results:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for ax,color in zip(axes,['default','redBlock']):
            for id,data in results.items():
                curves=data['analysis']['colors'][color]['curves'];ax.plot([x['k'] for x in curves],[x['R_observed'] for x in curves],marker='.',label=id)
            ax.set_xscale('log',base=2);ax.set_ylim(0,1.02);ax.set_xlabel('Number of train-state PCs');ax.set_ylabel('Observed transition energy R(k)');ax.set_title(color);ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(DEST/'state_pca_transition_energy.png',dpi=160);plt.close(fig)


def run_one(id,device,protocol):
    run=OUT/id;dest=DEST/id;dest.mkdir(parents=True,exist_ok=True)
    cfg=OmegaConf.load(run/'hydra.yaml');selection=json.loads((run/'selection.json').read_text())
    expected=selection['checkpoint_metrics']['5']['sha256'];checkpoint=run/'checkpoints/model_5.pth'
    if sha256(checkpoint)!=expected:raise RuntimeError(f'{id} checkpoint changed')
    provenance=dict(checkpoint_sha256=expected,replay_sha256=protocol['replay_sha256'],history_frames=3,frameskip=5)
    cache=dest/'features.npz';meta=dest/'features_identity.json'
    if cache.exists() and meta.exists() and json.loads(meta.read_text())==provenance:
        arrays=dict(np.load(cache,allow_pickle=False))
        train={k[len('train_'):]:v for k,v in arrays.items() if k.startswith('train_')}
        validation={color:{k[len(color)+1:]:v for k,v in arrays.items() if k.startswith(color+'_')} for color in ('default','redBlock')}
    else:
        model=load_model(checkpoint,cfg,int(cfg.num_action_repeat),torch.device(device));model.eval()
        transform=hydra.utils.instantiate(cfg.env.dataset.transform)
        train_paths=sorted(REPLAYS.glob('train_*.npz'));val_paths=sorted(REPLAYS.glob('val_*.npz'))
        train=extract(model,transform,train_paths,'default',device)
        validation={color:extract(model,transform,val_paths,color,device) for color in ('default','redBlock')}
        del model
        np.savez_compressed(cache,**{'train_'+k:v for k,v in train.items()},**{color+'_'+k:v for color,d in validation.items() for k,v in d.items()})
        save(meta,provenance)
    for key in ('physical_delta','physical_state','contact','actions','episode','transition'):
        assert np.array_equal(validation['default'][key],validation['redBlock'][key]),key
    analysis,bases=analyse(train,validation)
    np.savez_compressed(dest/'pca.npz',**bases)
    save(dest/'results.json',dict(id=id,checkpoint_sha256=expected,epoch=5,original_gate_passed=selection['selected_epoch']==5,protocol=protocol,analysis=analysis))
    report()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--device',default='cpu',choices=['cpu']);parser.add_argument('--threads',type=int,default=4);parser.add_argument('--once',action='store_true');args=parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'.worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(args.threads)
        paths=sorted(REPLAYS.glob('*.npz'))
        if len(list(REPLAYS.glob('train_*.npz')))!=48 or len(list(REPLAYS.glob('val_*.npz')))!=15:raise RuntimeError('Unexpected replay cohort')
        protocol=dict(name='transition-subspace-v2',ids=list(IDS),epoch=5,adaptive=False,pca_fit='train/default only',probe_fit='train/default only',ridge_feature_scaling='common train RMS; no per-PC whitening',
                      train_episodes=48,val_episodes=15,history_frames=3,frameskip=5,k_values=list(KS),ridge_lambda=1,
                      rank_definition='centered covariance entropy; singular and uncentered variants also saved',
                      replay_sha256={p.name:sha256(p) for p in paths},device=args.device,threads=args.threads)
        p=DEST/'protocol.json'
        if p.exists() and json.loads(p.read_text())!=protocol:raise RuntimeError('Immutable protocol changed')
        save(p,protocol);report()
        while True:
            pending=[]
            for id in IDS:
                p=DEST/id/'results.json'
                if p.exists():
                    saved=json.loads(p.read_text())
                    if saved['protocol']!=protocol:raise RuntimeError(f'{id} incompatible result')
                    continue
                if not (OUT/id/'selection.json').exists():pending.append(id);continue
                save(DEST/'status.json',dict(state='running',model=id,device=args.device,updated_unix=time.time()))
                print('Starting model',id,flush=True);run_one(id,args.device,protocol)
            save(DEST/'status.json',dict(state='waiting_for_epoch5' if pending else 'complete',pending=pending,updated_unix=time.time()))
            report()
            if not pending or args.once:return
            time.sleep(60)

if __name__=='__main__':
    try:main()
    except Exception as error:
        if not isinstance(error,BlockingIOError):save(DEST/'status.json',dict(state='failed',error=str(error),updated_unix=time.time()))
        raise
