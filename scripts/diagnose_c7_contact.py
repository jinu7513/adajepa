"""Event-labelled contact diagnostics with causal fixed-action adaptation.

The existing training/evaluation workers and simulator source are not modified.
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from env.pusht.pusht_wrapper import PushTWrapper
from datasets.pusht_dset import ACTION_MEAN, ACTION_STD, PROPRIO_MEAN, PROPRIO_STD
from plan import load_model
from planning.adajepa import AdaJEPATrainer
from scripts.factorial16 import OUT, sha256
from scripts.adaptation_gain import save

DEST=OUT/'C7'/'contact_diagnostics'


class ContactEnv(PushTWrapper):
    """Observe pusher-block impulses without changing the physics response."""
    def _handle_collision(self,arbiter,space,data):
        super()._handle_collision(arbiter,space,data)
        bodies={s.body for s in arbiter.shapes}
        if bodies=={self.agent,self.block}:
            self.pair_contacts+=len(arbiter.contact_point_set.points)
            self.pair_impulse+=float(arbiter.total_impulse.length)

    def gap(self):
        radius=next(iter(self.agent.shapes)).radius
        return min(s.point_query(self.agent.position).distance for s in self.block.shapes)-radius

    def measured_step(self,action):
        self.pair_contacts=0;self.pair_impulse=0.
        observation,_,_,info=self.step(action)
        return observation,info['state'],bool(self.pair_contacts),self.pair_impulse,self.gap()


def phases(contact):
    result=[]
    for i,c in enumerate(contact):
        prev=bool(contact[i-1]) if i else False
        result.append('onset' if c and not prev else 'sustained' if c else 'release' if prev else 'free')
    return result


def phi(states):
    s=torch.as_tensor(states,dtype=torch.float32)
    return torch.stack((s[...,2]/512,s[...,3]/512,s[...,4].sin(),s[...,4].cos()),-1)


def state_features(states):
    s=torch.as_tensor(states,dtype=torch.float32)
    return torch.cat((s[...,:2]/512,phi(s),s[...,5:7]/100),-1)


def gather(root,split,count,controls,dest):
    import pickle
    states=torch.load(root/split/'states.pth',map_location='cpu').float()
    velocities=torch.load(root/split/'velocities.pth',map_location='cpu').float()
    actions=torch.load(root/split/'rel_actions.pth',map_location='cpu').float()/100
    with (root/split/'seq_lengths.pkl').open('rb') as f:lengths=pickle.load(f)
    rng=np.random.default_rng(20261129 if split=='train' else 20261130)
    eligible=[i for i,n in enumerate(lengths) if n>=controls+1]
    selected=rng.permutation(eligible)[:count]
    env=ContactEnv(with_velocity=True);result=[]
    for i,ep in enumerate(selected):
        path=dest/f'{split}_{int(ep):04d}.npz'
        start=int(rng.integers(0,int(lengths[ep])-controls))
        if path.exists():
            d=dict(np.load(path));result.append(d);continue
        initial=torch.cat((states[ep,start,:5],velocities[ep,start])).numpy()
        env.pair_contacts=0;env.pair_impulse=0.
        _,state=env.prepare(10000+int(ep),initial)
        trace=[state];contacts=[];impulses=[];gaps=[env.gap()]
        act=actions[ep,start:start+controls].numpy()
        for action in act:
            _,state,c,imp,gap=env.measured_step(action)
            trace.append(state);contacts.append(c);impulses.append(imp);gaps.append(gap)
        d=dict(episode=np.array(ep),start=np.array(start),states=np.array(trace),actions=act,
               contact=np.array(contacts),impulse=np.array(impulses),gaps=np.array(gaps))
        if not np.isfinite(d['states']).all():raise RuntimeError('Nonfinite replay')
        np.savez_compressed(path,**d);result.append(d)
        print(f'replay {split} {i+1}/{len(selected)} contacts={sum(contacts)}',flush=True)
    env.close();return result


@torch.no_grad()
def encode_trace(model,transform,trace,color,device):
    env=ContactEnv(with_velocity=True)
    env.update_env({'color':{'default':'#778899','blue':'#003D99','green':'#006B3C','redBlock':'Red'}[color]})
    sampled=trace['states'][::5]
    env.pair_contacts=0;env.pair_impulse=0.
    env.prepare(1,sampled[0])
    rgb=[]
    for state in sampled:
        env._set_state(state)
        rgb.append(env._render_frame('rgb_array'))
    env.close()
    images=torch.as_tensor(np.stack(rgb)).permute(0,3,1,2).float()/255
    images=transform(images)
    state=torch.as_tensor(sampled,dtype=torch.float32)
    proprio=(torch.cat((state[:,:2],state[:,5:7]),-1)-PROPRIO_MEAN)/PROPRIO_STD
    obs={'visual':images.unsqueeze(0),'proprio':proprio.unsqueeze(0)}
    actions=(torch.as_tensor(trace['actions'],dtype=torch.float32)-ACTION_MEAN)/ACTION_STD
    actions=actions.reshape(-1,10).unsqueeze(0)
    padded=torch.cat((actions,torch.zeros_like(actions[:,:1])),1)
    z=model.encode({k:v.to(device) for k,v in obs.items()},padded.to(device)).detach()
    features=model.visual_only(z)[0].mean(1).cpu()
    contact=trace['contact'].reshape(-1,5).any(1)
    return dict(obs=obs,actions=actions,z=z,features=features,state=state,
                contact=contact,phase=phases(contact),trace=trace,color=color)


def fit_readout(features,targets):
    mean=features.mean(0);scale=features.std(0).clamp_min(1e-4)
    x=(features-mean)/scale;bias=targets.mean(0)
    weights=torch.linalg.solve(x.T@x+torch.eye(x.shape[1]),x.T@(targets-bias))
    return dict(mean=mean,scale=scale,bias=bias,weights=weights)


def readout(features,fit):
    return ((features.cpu()-fit['mean'])/fit['scale'])@fit['weights']+fit['bias']


def supervised_pairs(item):
    f=item['features'];s=item['state'];a=item['actions'][0]
    targets=phi(s);visual=[];state=[];delta=[]
    for t in range(2,len(a)):
        common=torch.cat((item['obs']['proprio'][0,t-2:t+1].flatten(),a[t-2:t+1].flatten()))
        visual.append(torch.cat((f[t-2:t+1].flatten(),common)))
        state.append(torch.cat((state_features(s[t-2:t+1]).flatten(),a[t-2:t+1].flatten())))
        delta.append(targets[t+1]-targets[t])
    return torch.stack(visual),torch.stack(state),torch.stack(delta)


def fit_mlp(x,y,steps=400):
    torch.manual_seed(20261129)
    xm=x.mean(0);xs=x.std(0).clamp_min(1e-4);ym=y.mean(0);ys=y.std(0).clamp_min(1e-4)
    x=(x-xm)/xs;y=(y-ym)/ys
    net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],128),torch.nn.ReLU(),
                            torch.nn.Linear(128,128),torch.nn.ReLU(),torch.nn.Linear(128,4))
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    for step in range(steps):
        idx=torch.randint(len(x),(min(256,len(x)),))
        loss=F.mse_loss(net(x[idx]),y[idx]);opt.zero_grad();loss.backward();opt.step()
    net.eval()
    with torch.no_grad():train_mse=float(((net(x)*ys+ym)-(y*ys+ym)).square().mean())
    return dict(net=net,xm=xm,xs=xs,ym=ym,ys=ys,training_mse=train_mse)


@torch.no_grad()
def mlp_predict(x,fit):return fit['net']((x-fit['xm'])/fit['xs'])*fit['ys']+fit['ym']


@torch.no_grad()
def forecast(model,z,t,horizon):
    # Only observed frames through t; future action tokens are prescribed inputs.
    current=z[:,max(0,t-2):t+1].clone()
    outputs=[]
    for h in range(horizon):
        pred=model.predict(current[:,-3:])[:,-1:]
        outputs.append(model.visual_only(pred)[0,0].mean(0).cpu())
        if h+1<horizon:
            pred=pred.clone()
            pred[...,-model.action_dim:]=z[:,t+h+1:t+h+2,...,-model.action_dim:]
            current=torch.cat((current,pred),1)
    return outputs


def analyse_item(model,trainer,item,fit,baselines,reconstruction,device):
    trainer.reset();records=[];z=item['z'];f=item['features'];state=item['state']
    contacts=item['contact'];source=item['trace'];a=item['actions'];obs=item['obs'];truth=phi(state)
    onset=np.flatnonzero(contacts)
    first=int(onset[0]) if len(onset) and source['gaps'][0]>0 else None
    vx,sx,delta=supervised_pairs(item)
    vp=mlp_predict(vx,baselines['visual']);sp=mlp_predict(sx,baselines['state'])
    decoded=readout(f,fit)
    reconstruction_errors=None
    if reconstruction is not None:
        q=reconstruction
        reconstructed=(((f-q['feature_mean'])/q['feature_scale'])@q['weights']+q['target_mean']).clamp(0,1)
        targets=F.interpolate(obs['visual'][0]*.5+.5,size=(56,56),mode='area').clamp(0,1).flatten(1)
        mask=(targets.reshape(-1,3,56,56).amin(1)<.9).unsqueeze(1).expand(-1,3,-1,-1).flatten(1)
        reconstruction_errors=((reconstructed-targets).square()*mask).sum(1)/mask.sum(1).clamp_min(1)
    frozen={}
    for t in range(2,len(a[0])):
        frozen[t]=forecast(model,z,t,min(3,len(a[0])-t))
    obs_buffer=[];act_buffer=[]
    for t in range(len(a[0])):
        if t>=2:
            adapted=forecast(model,z,t,min(3,len(a[0])-t))
            for h,(off,on) in enumerate(zip(frozen[t],adapted),1):
                target=f[t+h]
                po=readout(off,fit);pa=readout(on,fit)
                current=decoded[t]
                rec=dict(episode=int(source['episode']),start=int(source['start']),color=item['color'],
                         transition=t,horizon=h,phase=item['phase'][t],contact=bool(contacts[t]),
                         event_offset=None if first is None else t-first,
                         latent_off_mse=float((off-target).square().mean()),
                         latent_on_mse=float((on-target).square().mean()),
                         persistence_mse=float((f[t]-target).square().mean()),
                         readout_position_mse_px=float(((current[:2]-truth[t,:2])*512).square().mean()),
                         readout_angle_error_rad=float(torch.atan2(torch.sin(torch.atan2(current[2],current[3])-state[t,4]),
                                                                 torch.cos(torch.atan2(current[2],current[3])-state[t,4])).abs()),
                         forecast_off_position_mse_px=float(((po[:2]-truth[t+h,:2])*512).square().mean()),
                         forecast_on_position_mse_px=float(((pa[:2]-truth[t+h,:2])*512).square().mean()),
                         action_rms=float(a[0,t].square().mean().sqrt()),
                         actual_translation_px=float((state[t+h,2:4]-state[t,2:4]).norm()),
                         impulse=float(source['impulse'][5*t:5*(t+1)].sum()),
                         transient_contact=bool(contacts[t] and source['gaps'][5*t]>.5 and source['gaps'][5*(t+1)]>.5),
                         reconstruction_foreground_mse=None if reconstruction_errors is None else float(reconstruction_errors[t]))
                if h==1:
                    dy=delta[t-2]
                    rec.update(jepa_delta_off_position_mse_px=float(((po[:2]-current[:2]-dy[:2])*512).square().mean()),
                               jepa_delta_on_position_mse_px=float(((pa[:2]-current[:2]-dy[:2])*512).square().mean()),
                               visual_baseline_delta_position_mse_px=float(((vp[t-2,:2]-dy[:2])*512).square().mean()),
                               state_baseline_delta_position_mse_px=float(((sp[t-2,:2]-dy[:2])*512).square().mean()),
                               zero_delta_position_mse_px=float((dy[:2]*512).square().mean()))
                records.append(rec)
        # The observed transition is added only after its prediction is scored.
        segment={k:v[:,t:t+2] for k,v in obs.items()}
        obs_buffer.append(segment);act_buffer.append(a[:,t:t+1])
        obs_buffer=obs_buffer[-5:];act_buffer=act_buffer[-5:]
        trainer.finetune(obs_buffer,act_buffer,merge=True)
    return records


def summarize(dest,records,training,validation,baselines):
    def avg(rows,key):return float(np.mean([r[key] for r in rows]))
    groups=[]
    for color in ('default','redBlock'):
        for phase in ('free','onset','sustained','release'):
            for h in (1,2,3):
                rows=[r for r in records if r['color']==color and r['phase']==phase and r['horizon']==h]
                if not rows:continue
                group=dict(color=color,phase=phase,horizon=h,n=len(rows),episodes=len({r['episode'] for r in rows}))
                keys=['latent_off_mse','latent_on_mse','persistence_mse','readout_position_mse_px',
                      'readout_angle_error_rad','forecast_off_position_mse_px','forecast_on_position_mse_px',
                      'action_rms','actual_translation_px']
                if h==1:keys+=['jepa_delta_off_position_mse_px','jepa_delta_on_position_mse_px',
                               'visual_baseline_delta_position_mse_px','state_baseline_delta_position_mse_px','zero_delta_position_mse_px']
                for key in keys:group[key]=avg(rows,key)
                group['adaptation_relative_improvement_pct']=100*(group['latent_off_mse']-group['latent_on_mse'])/group['latent_off_mse']
                if all(r['reconstruction_foreground_mse'] is not None for r in rows):group['reconstruction_foreground_mse']=avg(rows,'reconstruction_foreground_mse')
                groups.append(group)
    events=[]
    for color in ('default','redBlock'):
        for offset in range(-3,6):
            rows=[r for r in records if r['color']==color and r['horizon']==1 and r['event_offset']==offset]
            if rows:
                events.append(dict(color=color,offset=offset,n=len(rows),episodes=len({r['episode'] for r in rows}),
                                   **{k:avg(rows,k) for k in ('latent_off_mse','latent_on_mse','readout_position_mse_px')}))
    all_counts={}
    for name,traces in [('train',training),('val',validation)]:
        all_counts[name]=dict(episodes=len(traces),control_steps=sum(len(t['contact']) for t in traces),
                              contact_control_steps=sum(int(t['contact'].sum()) for t in traces),
                              trajectories_with_contact=sum(bool(t['contact'].any()) for t in traces),
                              trajectories_starting_touching=sum(int(t['gaps'][0]<=0) for t in traces))
    one=[r for r in records if r['horizon']==1 and r['color']=='default']
    all_counts['val']['transient_contact_chunks']=sum(r['transient_contact'] for r in one)
    all_counts['val']['scored_contact_chunks']=sum(r['contact'] for r in one)
    limitations=['Fixed-action replay is not closed-loop control success.',
                 'Contact groups differ in motion/action magnitude; descriptive group differences are not causal.',
                 'First-contact curves exclude trajectories already touching at replay start; valid history starts after two chunks.',
                 'Replay is generated from held-out initial states/actions, not asserted identical to stored video dynamics.',
                 'Small auxiliary baselines trained on a limited replay set are diagnostics, not oracle upper bounds.',
                 'Both auxiliary MLPs predict block displacement/angle-vector changes; physical state is supplied only to the state baseline.',
                 'JEPA delta errors use an imperfect linear physical readout; cannot be equated to a fully supervised physical predictor.',
                 'Online ON is strictly causal, one Adam update per observed stride5 chunk, recent5 buffer; no query updates before scoring.',
                 'No training or setting selection on red or validation. No causal contact-specific weakness claim from reconstruction alone.']
    save(dest/'summary.json',dict(groups=groups,events=events,counts=all_counts,
                                baseline_training_mse={k:v['training_mse'] for k,v in baselines.items()},limitations=limitations))
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for color,c in [('default','tab:blue'),('redBlock','tab:red')]:
        points=[p for p in events if p['color']==color]
        x=[p['offset'] for p in points]
        axes[0].plot(x,[p['latent_off_mse'] for p in points],'-o',color=c,label=f'{color} OFF')
        axes[0].plot(x,[p['latent_on_mse'] for p in points],'--o',color=c,label=f'{color} ON')
        axes[1].plot(x,[math.sqrt(p['readout_position_mse_px']) for p in points],'-o',color=c,label=color)
        axes[2].plot(x,[p['n'] for p in points],'-o',color=c,label=color)
    for ax in axes:
        ax.axvline(0,color='gray',ls=':');ax.set_xlabel('Chunks relative to first contact chunk (5 controls each)');ax.legend(fontsize=8)
    axes[0].set_ylabel('Next-step latent MSE');axes[1].set_ylabel('Position readout RMSE (px)');axes[2].set_ylabel('Available trajectories')
    fig.suptitle('C7 first pusher-block contact: descriptive fixed-action replay, not closed-loop success')
    fig.tight_layout();fig.savefig(dest/'contact_event_curves.png',dpi=160);plt.close(fig)
    lines=['# C7 contact diagnostics','',
           'Actual pusher-block contact labels from the simulator. Frozen encoder, fixed prescribed actions; adaptive ON predicts before seeing each new transition.',
           '', '## One-step prediction and state readout','',
           '| Color | Phase | Windows / episodes | OFF latent MSE | ON latent MSE | ON improvement | Position readout RMSE |',
           '|---|---|---:|---:|---:|---:|---:|']
    for g in groups:
        if g['horizon']==1:lines.append(f"| {g['color']} | {g['phase']} | {g['n']} / {g['episodes']} | {g['latent_off_mse']:.5g} | {g['latent_on_mse']:.5g} | {g['adaptation_relative_improvement_pct']:+.1f}% | {math.sqrt(g['readout_position_mse_px']):.2f}px |")
    lines+=['','## Auxiliary physical-displacement predictors','',
            'All values below are position-change RMSE in pixels. Visual/state MLPs are separately supervised diagnostics; JEPA uses a linear readout. They do not have identical parameter counts or training objectives.',
            '', '| Color | Phase | Copy current position | State MLP | Frozen-visual MLP | JEPA OFF + readout | JEPA ON + readout |','|---|---|---:|---:|---:|---:|---:|']
    for g in groups:
        if g['horizon']==1:
            values=[math.sqrt(g[k]) for k in ['zero_delta_position_mse_px','state_baseline_delta_position_mse_px','visual_baseline_delta_position_mse_px','jepa_delta_off_position_mse_px','jepa_delta_on_position_mse_px']]
            lines.append(f"| {g['color']} | {g['phase']} | "+' | '.join(f'{v:.2f}' for v in values)+' |')
    lines+=['','## Sampling audit','',json.dumps(all_counts,indent=2),'','## Limits','']+['- '+x for x in limitations]
    (dest/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--train-episodes',type=int,default=48);p.add_argument('--val-episodes',type=int,default=21)
    p.add_argument('--controls',type=int,default=100);p.add_argument('--output',type=Path,default=DEST)
    args=p.parse_args();dest=args.output;dest.mkdir(parents=True,exist_ok=True)
    if args.controls%5 or args.controls<25:raise ValueError('controls must be a multiple of5, >=25')
    cfg=OmegaConf.load(OUT/'C7/hydra.yaml');selection=json.loads((OUT/'C7/selection.json').read_text())
    checkpoint=OUT/'C7/checkpoints'/f"model_{selection['selected_epoch']}.pth"
    digest=sha256(checkpoint);assert digest==selection['checkpoint_metrics'][str(selection['selected_epoch'])]['sha256']
    cache=dest/'replays';cache.mkdir(exist_ok=True)
    protocol=dict(checkpoint_sha256=digest,train_episodes=args.train_episodes,val_episodes=args.val_episodes,controls=args.controls,
                  description='real pusher-block post_solve contacts only; fixed actions, paired default/red; chronological recent5 adaptation; diagnostic supervised state/visual baselines; no main-model training')
    if (dest/'protocol.json').exists() and json.loads((dest/'protocol.json').read_text())!=protocol:raise RuntimeError('Protocol changed; use new output')
    save(dest/'protocol.json',protocol)
    root=Path(cfg.env.dataset.data_path)
    save(dest/'status.json',dict(stage='replay',time=time.time()))
    training=gather(root,'train',args.train_episodes,args.controls,cache)
    validation=gather(root,'val',args.val_episodes,args.controls,cache)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=load_model(checkpoint,cfg,int(cfg.num_action_repeat),device);model.eval()
    transform=hydra.utils.instantiate(cfg.env.dataset.transform)
    train_x=[];train_y=[];visual_x=[];state_x=[];delta_y=[]
    for i,trace in enumerate(training):
        for color in ('default','blue','green'):
            item=encode_trace(model,transform,trace,color,device)
            train_x.append(item['features']);train_y.append(phi(item['state']))
            vx,sx,dy=supervised_pairs(item);visual_x.append(vx);delta_y.append(dy);state_x.append(sx)
        print(f'train encoded {i+1}/{len(training)}',flush=True)
    readout_fit=fit_readout(torch.cat(train_x),torch.cat(train_y))
    y=torch.cat(delta_y)
    save(dest/'status.json',dict(stage='fit_auxiliary_baselines',time=time.time()))
    baselines={'visual':fit_mlp(torch.cat(visual_x),y),'state':fit_mlp(torch.cat(state_x),y)}
    torch.save(dict(readout=readout_fit,baselines=baselines),dest/'auxiliary_models.pth')
    trainer=AdaJEPATrainer(model,lr=.0005,steps=1,finetune_encoder=False,finetune_predictor=True,last_layer_only=True)
    decoder=OUT/'C7/reconstruction_probe/linear_decoder.pth'
    reconstruction=torch.load(decoder,map_location='cpu') if decoder.exists() else None
    records=[]
    for i,trace in enumerate(validation):
        for color in ('default','redBlock'):
            trainer.reset();item=encode_trace(model,transform,trace,color,device)
            records.extend(analyse_item(model,trainer,item,readout_fit,baselines,reconstruction,device))
            print(f'val scored {i+1}/{len(validation)} {color}',flush=True)
        save(dest/'records.json',records)
    summarize(dest,records,training,validation,baselines)
    save(dest/'status.json',dict(stage='complete',time=time.time()))


if __name__=='__main__':main()
