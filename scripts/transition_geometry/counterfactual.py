"""Live-rendered deterministic replay branches; frozen H1 action effects and ranking."""
import argparse,json,time
import pygame
from pathlib import Path
import numpy as np
import torch,hydra
from omegaconf import OmegaConf
from scipy.stats import spearmanr
from scripts.factorial16 import OUT,sha256
from scripts.adaptation_gain import save
from scripts.diagnose_c7_contact import ContactEnv
from scripts.probe_transition_subspaces import REPLAYS,fit_ridge,predict_ridge
from datasets.pusht_dset import ACTION_MEAN,ACTION_STD,PROPRIO_MEAN,PROPRIO_STD
from plan import load_model
from planning.objectives import create_objective_fn

COLORS=['default','redBlock']

def render_pair(env):
    """Change live shape paint only; restore it even if rendering fails."""
    shapes=list(env.block.shapes)
    old_colors=[shape.color for shape in shapes]
    before=np.array([*env.agent.position,*env.agent.velocity,env.agent.angle,
                     env.agent.angular_velocity,*env.block.position,*env.block.velocity,
                     env.block.angle,env.block.angular_velocity])
    images=[]
    try:
        for color in ['#778899','Red']:
            for shape in shapes:shape.color=pygame.Color(color)
            images.append(env._render_frame('rgb_array').copy())
    finally:
        for shape,color in zip(shapes,old_colors):shape.color=color
    after=np.array([*env.agent.position,*env.agent.velocity,env.agent.angle,
                    env.agent.angular_velocity,*env.block.position,*env.block.velocity,
                    env.block.angle,env.block.angular_velocity])
    assert np.array_equal(before,after), 'Rendering modified physics'
    # Some far-offscreen states can legitimately have no visible block. Bank
    # validation requires visible differences in each history/goal, separately.
    return np.stack(images)


def candidate_actions(base, count, seed, state_id):
    # Per-state RNG makes a resumed bank identical to an uninterrupted bank.
    rng=np.random.default_rng(np.random.SeedSequence([seed,state_id]))
    length=len(base);actions=[]
    for j in range(count):
        if j==0:a=base.copy()
        elif j<count//2:a=np.clip(base+rng.normal(0,.15,(length,2)),-1,1)
        else:a=np.tile(rng.uniform(-1,1,2),(length,1))
        actions.append(a)
    return np.stack(actions)


def validate_bank_arrays(arrays,count,horizon):
    assert arrays['actions'].shape==(count,5*horizon,2)
    assert arrays['history'].shape[:3]==(count,3,2)
    assert np.isfinite(arrays['end']).all()
    assert np.array_equal(arrays['full_start'],np.broadcast_to(arrays['full_start'][0],arrays['full_start'].shape))
    assert np.any(arrays['history'][:,:,0]!=arrays['history'][:,:,1]), 'Missing history color shift'
    assert np.any(arrays['goal_image'][0]!=arrays['goal_image'][1]), 'Missing goal color shift'
    assert np.any(arrays['future'][:,0]!=arrays['future'][:,1]), 'Missing future color shift'

def branch(trace,t,actions,seed):
    env=ContactEnv(with_velocity=True);env.pair_contacts=0;env.pair_impulse=0.
    _,s=env.prepare(seed,trace['states'][0]);history=[];histstates=[]
    # Reconstruct the entire simulator (including collision cache) from reset.
    for j in range(t+1):
        if j in [t-10,t-5,t]:history.append(render_pair(env));histstates.append(s.copy())
        if j<t:_,s,*_=env.measured_step(trace['actions'][j])
    start=s.copy();gap=env.gap();previous=bool(env.pair_contacts)
    full_start=np.array([*env.agent.position,*env.agent.velocity,env.agent.angle,env.agent.angular_velocity,*env.block.position,*env.block.velocity,env.block.angle,env.block.angular_velocity])
    contacts=[]
    for a in actions:
        _,s,c,_,_=env.measured_step(a);contacts.append(c)
    out=dict(history=np.stack(history),history_states=np.stack(histstates),start=start,full_start=full_start,end=s.copy(),future=render_pair(env),contact=np.array(contacts),gap=np.array(gap),previous_contact=np.array(previous))
    env.close();return out

def build_bank(dest,nstates,nactions,horizon=1):
    dest.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(20261201);paths=sorted(REPLAYS.glob('val_*.npz'))
    contract=dict(version='live-shape-color-v2',states=nstates,actions=nactions,horizon=horizon,seed=20261201,replays={p.name:sha256(p) for p in paths})
    contract_path=dest/'contract.json'
    if contract_path.exists():
        if json.loads(contract_path.read_text())!=contract:raise ValueError('Incompatible bank contract')
    elif list(dest.glob('start_*.npz')):raise ValueError('Refusing unversioned legacy bank')
    else:save(contract_path,contract)
    choices=[]
    for path in paths:
        trace=dict(np.load(path));ts=list(range(10,86,5))
        # Rotate phase preference across independent validation trajectories.
        desired=['free','near','sustained'][len(choices)%3]
        def phase(t):return 'sustained' if trace['contact'][t-5:t].any() else 'near' if trace['gaps'][t]<20 else 'free'
        eligible=[t for t in ts if phase(t)==desired];t=int(rng.choice(eligible or ts));choices.append((path,t,desired))
    metadata=[]
    for i,(path,t,desired) in enumerate(choices[:nstates]):
        p=dest/f'start_{i:03d}.npz'
        if p.exists():
            meta=json.loads(p.with_suffix('.json').read_text())
            if meta['bank_sha256']!=sha256(p):raise ValueError('Bank hash mismatch')
            validate_bank_arrays(dict(np.load(p)),nactions,horizon)
            metadata.append(meta);continue
        tr=dict(np.load(path));base=tr['actions'][t:t+5*horizon]
        acts=candidate_actions(base,nactions,20261201,i)
        branches=[branch(tr,t,a,20261201+i) for a in acts]
        repeat=branch(tr,t,acts[0],20261201+i)
        assert np.array_equal(repeat['end'],branches[0]['end'])
        assert np.array_equal(repeat['future'],branches[0]['future'])
        for b in branches:assert np.array_equal(b['full_start'],branches[0]['full_start'])
        # Alternate color from reset and replay tests render-only behavior.
        # render_pair switches only the render color and never steps physics.
        goal=branch(tr,t,tr['actions'][t:t+15],20261201+i)
        arrays={k:np.stack([b[k] for b in branches]) for k in branches[0]}
        arrays.update(actions=np.stack(acts),history_actions=tr['actions'][t-10:t].reshape(2,10),goal_state=goal['end'],goal_image=goal['future'])
        validate_bank_arrays(arrays,nactions,horizon)
        np.savez_compressed(p,**arrays)
        meta=dict(bank_sha256=sha256(p),episode=int(tr['episode']),source_sha256=sha256(path),source=str(path),origin_control=t,seed=20261201+i,desired_phase=desired,actual_start_gap=float(branches[0]['gap']),previous_contact=bool(branches[0]['previous_contact']),determinism_max_error=0.,actions=nactions,restoration='new simulator + exact full-prefix replay, no mid-trajectory _set_state',goal='same prefix followed by15 recorded controls; held-out goal, candidate horizon documented in manifest')
        save(p.with_suffix('.json'),meta);metadata.append(meta);print('bank',i+1,nstates,flush=True)
    save(dest/'manifest.json',dict(starts=metadata,requested_states=nstates,actual_states=len(metadata),branches=nactions,horizon_chunks=horizon,seed=20261201,proposal='recorded/local clipped[-1,1] and diverse constant relative controls[-1,1]; planner itself is unbounded, env Box is absolute-position legacy metadata',colors=COLORS,red_fit=False))

def bootstrap_ratio(numerator, denominator, indices):
    numerator=np.asarray(numerator,dtype=float);denominator=np.asarray(denominator,dtype=float)
    totals=denominator[indices].sum(1);valid=totals>1e-10
    values=numerator[indices].sum(1)[valid]/totals[valid]
    return dict(fidelity_ratio_of_sums=None if denominator.sum()<=1e-10 else float(numerator.sum()/denominator.sum()),
                low=None if not len(values) else float(np.quantile(values,.025)),
                high=None if not len(values) else float(np.quantile(values,.975)),
                undefined_bootstrap_resamples=int((~valid).sum()))

def tensor_obs(images,states,transform):
    x=torch.from_numpy(images.copy()).permute(0,1,4,2,3).float()/255
    sh=x.shape;x=transform(x.flatten(0,1));x=x.reshape(sh[0],sh[1],*x.shape[1:])
    s=torch.as_tensor(states,dtype=torch.float32)
    proprio=(torch.cat([s[...,:2],s[...,5:7]],-1)-PROPRIO_MEAN)/PROPRIO_STD
    return dict(visual=x,proprio=proprio)

@torch.no_grad()
def evaluate(dest,ids):
    manifest=json.loads((dest/'bank/manifest.json').read_text())
    horizon=manifest['horizon_chunks']
    records=[];ranking=[];raw=dest/'raw';raw.mkdir(exist_ok=True);torch.set_num_threads(2)
    for name in ids:
        run=OUT/name;cfg=OmegaConf.load(run/'hydra.yaml');checkpoint=run/'checkpoints/model_5.pth'
        assert sha256(checkpoint)==json.loads((run/'selection.json').read_text())['checkpoint_metrics']['5']['sha256']
        model=load_model(checkpoint,cfg,int(cfg.num_action_repeat),torch.device('cpu'));model.eval();transform=hydra.utils.instantiate(cfg.env.dataset.transform)
        feats=dict(np.load(OUT/'transition_subspaces'/name/'features.npz'));fit=fit_ridge(feats['train_observed_delta'],feats['train_physical_delta'])
        for p in sorted((dest/'bank').glob('start_*.npz')):
            b=dict(np.load(p));n=len(b['actions']);both={};phys=b['end'][:,2:5]-b['start'][:,2:5];phys[:,2]=np.arctan2(np.sin(phys[:,2]),np.cos(phys[:,2]))
            for ci,color in enumerate(COLORS):
                obs=tensor_obs(b['history'][:,:,ci],b['history_states'],transform)
                a=np.concatenate([np.broadcast_to(b['history_actions'],(n,2,10)),b['actions'].reshape(n,-1,10)],axis=1)
                aa=(torch.tensor(a,dtype=torch.float32).reshape(n,-1,2)-ACTION_MEAN)/ACTION_STD;aa=aa.reshape(n,-1,10)
                z=model.encode(obs,aa[:,:3]);_,roll=model.rollout(obs,aa);forecast=roll[:,-1:]
                future=tensor_obs(b['future'][:,ci,None],b['end'][:,None],transform)
                target=model.encode(future,torch.zeros(n,1,10));source=model.visual_only(z)[:,-1].mean(1)
                y=model.visual_only(target)[:,0].mean(1).numpy();yh=model.visual_only(forecast)[:,0].mean(1).numpy();delta=y-source.numpy();pd=yh-source.numpy()
                u=y-y.mean(0);uh=yh-yh.mean(0);e=yh-y;offset=e.mean(0);res=e-offset;energy=float(np.square(u).sum());predenergy=float(np.square(uh).sum())
                assert np.allclose(np.square(e).mean(0).sum(),np.square(offset).sum()+np.square(res).mean(0).sum(),rtol=1e-4,atol=1e-6)
                pp=predict_ridge(pd,fit);po=predict_ridge(delta,fit)
                err=pp-phys;err[:,2]=np.arctan2(np.sin(err[:,2]),np.cos(err[:,2]))
                records.append(dict(id=name,start=p.stem,color=color,n=n,observed_effect_energy=energy,predicted_effect_energy=predenergy,fidelity=None if energy<1e-10 else float(np.square(uh-u).sum()/energy),offset_error=float(n*np.square(offset).sum()),action_error=float(np.square(res).sum()),total_error=float(np.square(e).sum()),predicted_block_rmse=float(np.sqrt(np.square(err[:,:2]).sum(1).mean())),rotation_mae=float(np.abs(err[:,2]).mean()*180/np.pi),contact_branches=int(b['contact'].any(1).sum())))
                goal=tensor_obs(np.broadcast_to(b['goal_image'][ci],(n,1,*b['goal_image'][ci].shape)).copy(),np.broadcast_to(b['goal_state'],(n,1,7)).copy(),transform)
                zg=model.encode(goal,torch.zeros(n,1,10));zo,_=model.separate_emb(forecast);zt,_=model.separate_emb(zg)
                costs=create_objective_fn(1,2,'staged')(zo,zt,step=0).numpy()
                pos=np.linalg.norm(b['end'][:,:4]-b['goal_state'][:4],axis=1);da=b['end'][:,4]-b['goal_state'][4];angle=np.abs(np.arctan2(np.sin(da),np.cos(da)))
                truecost=(pos/20)**2+(angle/(np.pi/9))**2;best=int(np.argmin(costs));success=(pos<20)&(angle<np.pi/9);corr=spearmanr(costs,truecost).statistic
                ranking.append(dict(id=name,start=p.stem,color=color,selected=best,regret=float(truecost[best]-truecost.min()),selected_success=bool(success[best]),oracle_success=bool(success.any()),spearman=None if not np.isfinite(corr) else float(corr),top5_overlap=len(set(np.argsort(costs,kind='stable')[:5])&set(np.argsort(truecost,kind='stable')[:5]))))
                both[color]=(u,uh)
                np.savez_compressed(raw/f'{name}_{p.stem}_{color}.npz',observed=y,predicted=yh,observed_delta=delta,predicted_delta=pd,decoded_observed=po,decoded_predicted=pp,physical_delta=phys,cost=costs,physical_cost=truecost,success=success)
            ud,hd=both['default'];ur,hr=both['redBlock'];den=.5*(np.square(ud).sum()+np.square(ur).sum())
            for rec in records[-2:]:rec.update(encoder_color_error=None if den<1e-10 else float(np.square(ud-ur).sum()/den),predictor_color_error=None if den<1e-10 else float(np.square(hd-hr).sum()/den))
            save(dest/'metrics.json',dict(records=records,ranking=ranking));print(name,p.stem,'done',flush=True)
        del model
    from scripts.transition_geometry.analyse import csvwrite
    csvwrite(dest/'effect_metrics.csv',records);csvwrite(dest/'ranking.csv',ranking)
    # Trajectory bootstrap: each bank start is from a different source episode.
    summary=[];rng=np.random.default_rng(20261201);starts=sorted(set(r['start'] for r in records));ix=rng.integers(0,len(starts),(20000,len(starts)))
    for name in ids:
        for color in COLORS:
            rr=sorted([r for r in records if r['id']==name and r['color']==color],key=lambda r:r['start']);den=np.array([r['observed_effect_energy'] for r in rr]);num=np.array([r['action_error'] for r in rr])
            summary.append(dict(id=name,color=color,clusters=len(starts),**bootstrap_ratio(num,den,ix)))
    save(dest/'summary.json',dict(metrics=summary,bootstrap_seed=20261201,resamples=20000,horizon_chunks=horizon,physical_readout_training_horizon=1,physical_readout_caveat='H3 uses a transferred H1 readout; not a matched H3 forecast accuracy test',warning='Smoke uncertainty not inferential; full cohort only15 independent trajectories. Readouts inherited from legacy render cache. Ranking is a candidate-bank diagnostic, not MPC success.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ci,color in enumerate(COLORS):
        for j,name in enumerate(ids):
            rr=[r for r in records if r['id']==name and r['color']==color];den=sum(r['observed_effect_energy'] for r in rr)
            off=sum(r['offset_error'] for r in rr)/max(den,1e-10);eff=sum(r['action_error'] for r in rr)/max(den,1e-10)
            axes[ci].bar(j,off,label='offset' if j==0 else None);axes[ci].bar(j,eff,bottom=off,label='action dependent' if j==0 else None)
        axes[ci].set_xticks(range(len(ids)),ids);axes[ci].set_title(color);axes[ci].legend()
    fig.tight_layout();fig.savefig(dest/'error_decomposition.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for ci,color in enumerate(COLORS):ax.bar(np.arange(len(ids))+ci*.35,[np.mean([r['regret'] for r in ranking if r['id']==name and r['color']==color]) for name in ids],width=.35,label=color)
    ax.set_xticks(np.arange(len(ids))+.175,ids);ax.set_ylabel('Fixed-bank physical regret (see horizon manifest)');ax.legend();fig.tight_layout();fig.savefig(dest/'ranking_regret.png');plt.close(fig)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);p.add_argument('--states',type=int,default=3);p.add_argument('--actions',type=int,default=8);p.add_argument('--horizon',type=int,choices=[1,3],default=1);p.add_argument('--models',nargs='+',default=['C4','C5','C6','C7','D7']);a=p.parse_args();a.dest.mkdir(parents=True,exist_ok=True)
    t=time.time();save(a.dest/'provenance.json',dict(script_sha256=sha256(Path(__file__)),args=vars(a)|{'dest':str(a.dest)},version='counterfactual-v2'))
    save(a.dest/'status.json',dict(state='running',stage='bank',states=a.states,actions=a.actions))
    build_bank(a.dest/'bank',a.states,a.actions,a.horizon);save(a.dest/'status.json',dict(state='running',stage='inference'))
    evaluate(a.dest,a.models);save(a.dest/'status.json',dict(state='complete',elapsed_seconds=time.time()-t,states=a.states,actions=a.actions,models=a.models,horizon_chunks=a.horizon))
if __name__=='__main__':
    try:main()
    except Exception as error:
        import sys
        if '--dest' in sys.argv:
            save(Path(sys.argv[sys.argv.index('--dest')+1])/'status.json',dict(state='failed',error=repr(error)))
        raise
