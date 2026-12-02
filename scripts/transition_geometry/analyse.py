"""Read-only cached-feature follow-up. No training or deployment mutations."""
import argparse,csv,json,subprocess,shutil
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.factorial16 import OUT,sha256
from scripts.adaptation_gain import save,off_identity,DEST as ADAPT
from scripts.report_factorial16 import outcomes
from scripts.deploy_factorial16_all import result as deployment
from scripts.eval_c4567_adaptive_cem import result as adaptive
from scripts.probe_transition_subspaces import fit_ridge,predict_ridge,REPLAYS

KS=[1,4,8,16,32,64,128,384]
SEED=20261201

def csvwrite(p,rows):
    if not rows:return
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def interval(v,indices):
    samples=v[indices].mean(1)*100
    return dict(estimate_pp=float(v.mean()*100),low_pp=float(np.quantile(samples,.025)),high_pp=float(np.quantile(samples,.975)))

def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    save(dest/'run_status.json',dict(P0='running',P1='pending',P2='pending',P3='pending',P4='proposal_only',P5='proposal_only'))
    rows=json.loads((OUT/'manifest.json').read_text());sources={};cells=[];paired=[];data={}
    for row in rows:
        sel=Path(row['output'])/'selection.json'
        if sel.exists():
            expected=json.loads(sel.read_text())['checkpoint_metrics']['5']['sha256']
            actual=sha256(Path(row['output'])/'checkpoints/model_5.pth');assert actual==expected
            sources[row['id']]=dict(checkpoint_sha256=actual,selection_sha256=sha256(sel))
        for planner in ['cem','gd']:
            for color in ['default','redBlock']:
                v,p,gate=deployment(row,planner,color)
                cells.append(dict(id=row['id'],planner=planner,color=color,adaptive=True,gate=gate,n=0 if v is None else len(v),successes=None if v is None else sum(v.values()),path=str(p)))
                if v is not None:data[row['id'],planner,color,True]=np.array([v[i] for i in range(50)],dtype=float)
                if row['id'] in ['C4','C5','C6','C7'] and planner=='cem':v,p=adaptive(row,color,False)
                elif row['id'] in ['D6','D7']:
                    p=ADAPT/row['id']/planner/color;v=outcomes(p,expected=off_identity(row,planner))
                else:v=None;p=None
                if v is not None:
                    data[row['id'],planner,color,False]=np.array([v[i] for i in range(50)],dtype=float)
                    cells.append(dict(id=row['id'],planner=planner,color=color,adaptive=False,gate=gate,n=50,successes=sum(v.values()),path=str(p)))
    for key,v in data.items():
        for i,s in enumerate(v):paired.append(dict(id=key[0],planner=key[1],color=key[2],adaptive=key[3],task=i,success=int(s)))
    rng=np.random.default_rng(SEED);idx=rng.integers(0,50,(20000,50));stats=[];tests=[]
    for group in [('C4','C5','C6','C7'),('D4','D5','D6','D7'),('D0','D1','D2','D3')]:
        for planner in ['cem','gd']:
            for color in ['default','redBlock']:
                interactions={}
                for on in [False,True]:
                    keys=[(m,planner,color,on) for m in group]
                    if not all(k in data for k in keys):continue
                    a,b,c,d=[data[k] for k in keys];delta=d-b-c+a;interactions[on]=delta
                    stats.append(dict(group='/'.join(group),planner=planner,color=color,contrast='interaction',adaptive=str(on),**interval(delta,idx)))
                    for m,n in [(group[3],group[1]),(group[3],group[2])]:
                        x,y=data[m,planner,color,on],data[n,planner,color,on]
                        win=int(((x==1)&(y==0)).sum());lose=int(((x==0)&(y==1)).sum())
                        tests.append(dict(a=m,b=n,planner=planner,color=color,adaptive=on,both_success=int(((x==1)&(y==1)).sum()),a_only=win,b_only=lose,both_fail=int(((x==0)&(y==0)).sum()),exact_mcnemar_p=1. if win+lose==0 else float(binomtest(win,win+lose,.5).pvalue),**interval(x-y,idx)))
                if len(interactions)==2:stats.append(dict(group='/'.join(group),planner=planner,color=color,contrast='ON interaction minus OFF interaction',adaptive='gain',**interval(interactions[True]-interactions[False],idx)))
    for name,records in [('deployment.csv',cells),('paired_tasks.csv',paired),('interactions.csv',stats),('paired_tests.csv',tests)]:csvwrite(dest/name,records)
    save(dest/'snapshot.json',dict(time=datetime.now(ZoneInfo('America/New_York')).isoformat(),cells=cells,status={str(p.relative_to(OUT)):json.loads(p.read_text()) for p in OUT.glob('*/status.json')},sources=sources))
    save(dest/'analysis_manifest.json',dict(version='geometry-followup-v1',bootstrap_seed=SEED,resamples=20000,resampling='paired task IDs; not training seeds',source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),dirty_status=subprocess.check_output(['git','status','--short'],text=True),source_hashes={str(p):sha256(p) for p in [Path(__file__),OUT/'manifest.json',OUT/'execution_protocol.json']},checkpoint_identities=sources,red_fit=False,fit='default train only; lambda1 common RMS',validation='15 source trajectories,270 correlated windows',pending=['D4/D5 feature diagnostics','S0/S7 results'],tests='Numerical projection decomposition assertions; actual checkpoint hashes; validated completion identities'))
    fig,ax=plt.subplots(figsize=(10,4))
    for i,s in enumerate(stats):
        ax.errorbar(i,s['estimate_pp'],yerr=[[s['estimate_pp']-s['low_pp']],[s['high_pp']-s['estimate_pp']]],fmt='o')
    ax.set_xticks(range(len(stats)),[s['group']+' '+s['planner']+' '+s['color']+' '+s['adaptive'] for s in stats],rotation=75,fontsize=7);ax.axhline(0,color='gray');ax.set_ylabel('Interaction (pp), paired 95% bootstrap');fig.tight_layout();fig.savefig(dest/'interaction.png');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,color in zip(axes,['default','redBlock']):
        for offset,on in [(-.15,False),(.15,True)]:
            ids=['D0','S0','C0','D7','S7','C7'];vals=[data.get((m,'cem',color,on)) for m in ids]
            ax.bar(np.arange(6)+offset,[np.nan if v is None else 100*v.mean() for v in vals],width=.3,label='ON' if on else 'OFF')
        ax.set_xticks(range(6),ids);ax.set_ylim(0,100);ax.set_title(color+' (blank = unavailable)');ax.legend()
    fig.tight_layout();fig.savefig(dest/'appearance_success.png');plt.close(fig)
    projection=[];angles=[];probes=[];model_ids=[];spectra={};align=[]
    for folder in sorted((OUT/'transition_subspaces').iterdir()):
        if not (folder/'features.npz').exists():continue
        name=folder.name;model_ids.append(name);print('Analysing',name,flush=True)
        meta=json.loads((folder/'features_identity.json').read_text());assert meta['checkpoint_sha256']==sources[name]['checkpoint_sha256']
        for replay,h in meta['replay_sha256'].items():assert sha256(REPLAYS/replay)==h
        shutil.copy2(folder/'features_identity.json',dest/(name+'_features_identity.json'))
        f=dict(np.load(folder/'features.npz'));b=dict(np.load(folder/'pca.npz'))
        tr={k[6:]:v for k,v in f.items() if k.startswith('train_')}
        def pusher(split,episodes,transitions):
            bank={int(np.load(p)['episode']):np.load(p)['states'] for p in REPLAYS.glob(split+'_*.npz')}
            return np.array([bank[int(e)][(int(t)+1)*5,:2]-bank[int(e)][int(t)*5,:2] for e,t in zip(episodes,transitions)])
        trpush=pusher('train',tr['episode'],tr['transition'])
        for color in ['default','redBlock']:
            d={k[len(color)+1:]:v for k,v in f.items() if k.startswith(color+'_')};push=pusher('val',d['episode'],d['transition'])
            for key in ['z','observed_delta','predicted_delta']:
                s=np.linalg.svd(d[key]-d[key].mean(0),compute_uv=False);spectra[name+'_'+color+'_'+key]=s*s
            obs=d['observed_delta'].astype(float);pred=d['predicted_delta'].astype(float);e=pred-obs
            for basisname,basis in [('state',b['state_pca_basis']),('transition',b['observed_transition_pca_basis'])]:
                for k in KS:
                    u=basis[:,:k];ep=e@u;op=obs@u;pp=pred@u
                    for label,x in [('error',e),('observed',obs),('predicted',pred)]:
                        assert np.allclose(np.square(x).sum(),np.square(x@u).sum()+np.square(x-(x@u)@u.T).sum(),rtol=1e-6,atol=1e-8)
                    for side,err,en,penergy in [('leading',np.square(ep).sum(),np.square(op).sum(),np.square(pp).sum()),('complement',np.square(e-ep@u.T).sum(),np.square(obs-op@u.T).sum(),np.square(pred-pp@u.T).sum())]:
                        projection.append(dict(id=name,color=color,basis=basisname,k=k,side=side,error_energy=float(err),observed_energy=float(en),predicted_energy=float(penergy),normalized_error=None if en<1e-10 else float(err/en),near_zero=bool(en<1e-10)))
            for k in KS:
                u=b['state_pca_basis'][:,:k]
                for feature,tx,ox,px in [('leading',tr['observed_delta']@u,obs@u,pred@u),('complement',tr['observed_delta']-tr['observed_delta']@u@u.T,obs-obs@u@u.T,pred-pred@u@u.T),('state_only',tr['z'],d['z'],d['z']),('pusher_only',trpush,push,push)]:
                    if feature in ['state_only','pusher_only'] and k!=384:continue
                    targets=np.column_stack([tr['physical_delta'],trpush,tr['actions']]);fit=fit_ridge(tx,targets)
                    for origin,x in [('observed',ox),('predicted',px)]:
                        y=predict_ridge(x,fit);truth=np.column_stack([d['physical_delta'],push,d['actions']])
                        for group,mask in [('all',np.ones(len(x),bool)),('contact',d['contact']),('no_contact',~d['contact']),('moving',d['moving'])]:
                            if not mask.any():continue
                            diff=y[mask]-truth[mask];da=np.arctan2(np.sin(diff[:,2]),np.cos(diff[:,2]))
                            probes.append(dict(id=name,color=color,k=k,feature=feature,origin=origin,group=group,n=int(mask.sum()),block_rmse=float(np.sqrt(np.square(diff[:,:2]).sum(1).mean())),rotation_mae=float(np.abs(da).mean()*180/np.pi),pusher_rmse=float(np.sqrt(np.square(diff[:,3:5]).sum(1).mean())),action_rmse=float(np.sqrt(np.square(diff[:,5:]).mean()))))
                        if k==384 and feature=='leading':np.savez_compressed(dest/f'{name}_{color}_physical_predictions.npz',episode=d['episode'],transition=d['transition'],observed=predict_ridge(ox,fit),predicted=predict_ridge(px,fit),truth=truth,contact=d['contact'],moving=d['moving'])
        for k in KS[:-1]:
            s=np.linalg.svd(b['state_pca_basis'][:,:k].T@b['observed_transition_pca_basis'][:,:k],compute_uv=False)
            angles.append(dict(id=name,k=k,mean_angle_deg=float(np.arccos(np.clip(s,0,1)).mean()*180/np.pi),affinity=float(np.square(s).mean())))
    for fn,records in [('projection.csv',projection),('train_state_transition_angles.csv',angles),('fresh_physical_probes.csv',probes)]:csvwrite(dest/fn,records)
    np.savez_compressed(dest/'spectra.npz',**spectra)
    for key in ['z','observed_delta','predicted_delta']:
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        for ci,color in enumerate(['default','redBlock']):
            for m in model_ids:
                power=spectra[m+'_'+color+'_'+key];p=power/power.sum();axes[0,ci].semilogy(np.arange(1,len(p)+1),p,label=m);axes[1,ci].plot(np.cumsum(p),label=m)
            axes[0,ci].set_title(color+' '+key);axes[0,ci].legend();axes[1,ci].set_ylabel('Centered cumulative variance')
        fig.tight_layout();fig.savefig(dest/(key+'_spectra.png'));plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ci,color in enumerate(['default','redBlock']):
        for j,metric in enumerate(['block_rmse','pusher_rmse','action_rmse']):
            ax=axes[ci,j]
            for m in model_ids:
                points=[p for p in probes if p['id']==m and p['color']==color and p['feature']=='leading' and p['origin']=='predicted' and p['group']=='all'];ax.plot([p['k'] for p in points],[p[metric] for p in points],label=m)
            ax.set_xscale('log',base=2);ax.set_title(color+' '+metric);ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(dest/'topk_physical.png');plt.close(fig)
    shutil.copy2(OUT/'transition_subspaces/state_pca_transition_energy.png',dest/'R_k_existing.png')
    shutil.copy2(OUT/'transition_subspace_audit/report.md',dest/'existing_alignment.md')
    shutil.copy2(OUT/'c4567_shape_noise/report.md',dest/'noise_L_scope.md')
    save(dest/'run_status.json',dict(P0='pending: existing All16/D4/D5/S workers; available results audited',P1='complete for available cached models; pending D4/D5 and conditional pusher-matched analysis',P2='pending smoke',P3='pending P2',P4='proposal_only',P5='proposal_only'))
    (dest/'test_log.txt').write_text('PASS: checkpoint SHA256, replay SHA256, completion identity, paired IDs 0..49, projection energy decomposition. Bootstrap 20000 seed20261201. No original outputs changed.\n')
    (dest/'report.md').write_text('''# Transition geometry follow-up\n\nAvailable deployments were validated using completion identities and checkpoint hashes; paired task bootstrap and exact McNemar tests are in CSV. Missing cells remain missing. Single training seed; exploratory unadjusted multiple contrasts.\n\nCached features use existing protocol v2, 864 train and270 validation windows/color, 48/15 trajectories. Fresh default-train ridge readouts use lambda1 and a common RMS scale. Leading/complementary state PCs, current-state-only and pusher-only controls are included. Pusher-only uses actual future displacement and is an explanatory control, not an available planner input. Projection errors decompose exactly under both train-state and train-transition bases.\n\nObservations: C7's color robustness is largely present OFF; C5's lower rank does not imply superior physical prediction. Mechanism remains a hypothesis. Noise/L does not establish universal C7 superiority.\n\nCritical audit: existing encode_trace uses _set_state for rendering, which advances physics one simulation tick and does not restore all body velocities. Existing cached diagnostics are preserved as legacy measurements, not certified exact physical-state renders. Counterfactual bank must render live simulation states directly and reconstruct full simulator history per branch. This may matter near contact and warrants a separately versioned cache correction before definitive physical claims.\n\nPending: existing D4/D5/S and All16 completion, counterfactual smoke/full benchmark, action ranking/regret, motion-matched conditional effects and clustered trajectory uncertainty. No P4/P5 training launched.\n''')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);a=p.parse_args();main(a.dest)
