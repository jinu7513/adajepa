"""Separate bounded, frozen five-step evaluator. No training or adaptation.
Private preparation freezes this source, replay provenance and the fresh interface.
"""
import argparse
import csv
import fcntl
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

LIVE = Path('/home/jinwoo/adajepa-two-track')
ROOT = LIVE / 'two_track_outputs/seed0_a5500/factorial16'
FRESH = ROOT / 'matched_fresh_predictor_20261206'
DEST = ROOT / 'fresh_open_loop_5step_20261206'
OLD = ROOT / 'transition_geometry_followup/20261201_v2/full_h3/bank'
REPLAYS = ROOT / 'C7/contact_diagnostics/replays'
QUEUE = Path('/home/jinwoo/adajepa-visual-robustness/long_training_20261202')
PYTHON = '/home/jinwoo/.venvs/adajepa/bin/python'
JOB = 'fresh_s7_c7_open_loop_5step_20261206'
DEPENDENCY = 'matched_fresh_s7_c7_data_efficiency_20261206'
SEED = 20261206
COLORS = ('default', 'redBlock')


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def immutable(path, value):
    if Path(path).exists():
        assert read(path) == value, str(path)
    else:
        save(path, value)


def imports():
    sys.path.insert(0, str(LIVE))
    import torch
    torch.set_num_threads(2)
    from scripts import frozen_predictor_study
    return frozen_predictor_study


def prepare():
    import numpy as np
    DEST.mkdir(parents=True, exist_ok=True)
    dst = DEST / 'runner.py'
    if dst.exists():
        assert digest(dst) == digest(__file__)
    else:
        shutil.copyfile(__file__, dst)
    fresh = read(FRESH / 'protocol.json')
    pins = dict(fresh['pinned_files'])
    for p in (dst, FRESH / 'protocol.json', OLD / 'manifest.json', OLD / 'contract.json',
              LIVE / 'scripts/diagnose_c7_contact.py', LIVE / 'scripts/probe_transition_subspaces.py'):
        pins[str(p)] = digest(p)
    train = sorted(REPLAYS.glob('train_*.npz'))
    assert len(train) == 48
    pool = []
    for path in train:
        pins[str(path)] = digest(path)
        with np.load(path) as a:
            assert path.name == f'train_{int(a["episode"]):04d}.npz'
            for offset in range(len(a['actions']) - 25 + 1):
                pool.append(dict(source=str(path), episode=int(a['episode']),
                                 offset=offset, dataset_offset=int(a['start']) + offset))
    rng = np.random.default_rng(SEED)
    starts = []
    for i in range(15):
        path = OLD / f'start_{i:03d}.json'
        m = read(path)
        src = Path(m['source'])
        assert src.name == f'val_{m["episode"]:04d}.npz'
        assert digest(src) == m['source_sha256']
        assert digest(path.with_suffix('.npz')) == m['bank_sha256']
        for p in (src, path, path.with_suffix('.npz')):
            pins[str(p)] = digest(p)
        with np.load(src) as tr:
            assert int(tr['episode']) == m['episode'] and m['origin_control'] >= 10
            assert len(tr['actions']) >= m['origin_control']
            source_offset = int(tr['start'])
        choices = [pool[int(j)] for j in rng.integers(len(pool), size=32)]
        starts.append(dict(id=i, source=m, source_dataset_offset=source_offset,
                           action_windows=choices, duplicate_windows=32-len({(c['source'], c['offset']) for c in choices})))
    contract = dict(version='fresh-five-step-v1', seed=SEED, starts=starts,
                    action_pool='48 archived TRAIN replay trajectories; uniform contiguous 25-control windows, replacement',
                    pool_windows=len(pool), colors=list(COLORS), history=3, horizon=5, controls_per_step=5,
                    reset='Exact archived H3 trace reset seed/state plus complete trace prefix; not an original dataset episode reset',
                    cluster='VAL source episode; train and val numeric episode namespaces are distinct')
    immutable(DEST / 'bank_manifest.json', contract)
    pins[str(DEST / 'bank_manifest.json')] = digest(DEST / 'bank_manifest.json')
    protocol = dict(version='fresh-five-step-v1', authorization='User requested implementation and queue registration, December6',
                    gpu_seconds=4*3600, storage_bytes=10*1024**3, pinned_files=pins,
                    dependency=DEPENDENCY, primary_cells=24, predictor_step=10000, n=8192,
                    fit_ids=[c['id'] for c in fresh['fit_cells'] if c['n'] == 8192],
                    bootstrap_draws=2000, bootstrap_seed=SEED,
                    scope='Float32, history3, predicted visual and proprio feedback, no learning/adaptation, visual384 primary',
                    benchmark='CPU replay/full32 gate before registration; GPU full32 five-step benchmark at admitted startup, stop if projected total exceeds cap')
    assert len(protocol['fit_ids']) == 12
    immutable(DEST / 'protocol.json', protocol)
    validate()


def validate():
    p = read(DEST / 'protocol.json')
    for path, expected in p['pinned_files'].items():
        assert digest(path) == expected, f'Changed pinned input: {path}'
    return p


def branch(meta, actions):
    import numpy as np
    imports()
    from scripts.transition_geometry.counterfactual import ContactEnv, render_pair
    tr = dict(np.load(meta['source']))
    env = ContactEnv(with_velocity=True)
    env.pair_contacts = 0
    env.pair_impulse = 0.
    try:
        _, state = env.prepare(meta['seed'], tr['states'][0])
        history, history_states = [], []
        t = meta['origin_control']
        for j in range(t+1):
            if j in (t-10, t-5, t):
                history.append(render_pair(env))
                history_states.append(state.copy())
            if j < t:
                _, state, *_ = env.measured_step(tr['actions'][j])
        full_start = np.array([*env.agent.position, *env.agent.velocity, env.agent.angle,
                               env.agent.angular_velocity, *env.block.position, *env.block.velocity,
                               env.block.angle, env.block.angular_velocity])
        future, states, contact = [], [], []
        for k, a in enumerate(actions):
            _, state, c, _, _ = env.measured_step(a)
            states.append(state.copy())
            contact.append(c)
            if (k+1) % 5 == 0:
                future.append(render_pair(env))
        return dict(history=np.stack(history), history_states=np.stack(history_states),
                    full_start=full_start, future=np.stack(future), states=np.stack(states),
                    contact=np.asarray(contact), history_actions=tr['actions'][t-10:t].reshape(2, 10))
    finally:
        env.close()


def build_start(entry):
    import numpy as np
    actions = []
    for c in entry['action_windows']:
        with np.load(c['source']) as tr:
            actions.append(tr['actions'][c['offset']:c['offset']+25])
    branches = [branch(entry['source'], a) for a in actions]
    first = branches[0]
    for b in branches[1:]:
        for key in ('history', 'history_states', 'full_start', 'history_actions'):
            assert np.array_equal(b[key], first[key]), key
    repeat = branch(entry['source'], actions[0])
    for key in first:
        assert np.array_equal(first[key], repeat[key]), key
    with np.load(OLD / f'start_{entry["id"]:03d}.npz') as old:
        for key in ('history', 'history_states', 'full_start'):
            assert np.array_equal(first[key], old[key][0]), f'H3 history mismatch: {key}'
    assert np.any(first['history'][:, 0] != first['history'][:, 1])
    out = {key: np.stack([b[key] for b in branches]) for key in ('future', 'states', 'contact')}
    out.update({key: first[key] for key in ('history', 'history_states', 'full_start', 'history_actions')})
    out['actions'] = np.stack(actions)
    assert out['future'].shape == (32, 5, 2, 224, 224, 3)
    assert np.isfinite(out['states']).all()
    path = DEST / 'bank' / f'start_{entry["id"]:03d}.npz'
    assert not path.exists(), 'Preserve prior bank'
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **out)
    save(path.with_suffix('.json'), dict(sha256=digest(path), history_replay_exact=True,
                                       repeated_branch_exact=True, contact_steps=int(out['contact'].sum())))
    return out


def cpu_gate():
    import numpy as np
    validate()
    start = time.monotonic()
    entries = read(DEST / 'bank_manifest.json')['starts']
    records = []
    for e in entries:
        # Exact equality with the archived bank checks velocities and collision-prefix reconstruction.
        b = branch(e['source'], np.zeros((25, 2)))
        with np.load(OLD / f'start_{e["id"]:03d}.npz') as old:
            for k in ('history', 'history_states', 'full_start'):
                assert np.array_equal(b[k], old[k][0]), (e['id'], k)
        records.append(dict(start=e['id'], episode=e['source']['episode'], exact=True))
    t = time.monotonic()
    b = build_start(entries[0])
    seconds = time.monotonic()-t
    save(DEST / 'cpu_replay_gate.json', dict(state='passed', records=records,
         first_start_32_candidates_seconds=seconds, projected_15_starts_seconds=15*seconds,
         seconds=time.monotonic()-start, bank_first_sha256=digest(DEST/'bank/start_000.npz'),
         contact_steps=int(b['contact'].sum()), noncontact_steps=int((~b['contact']).sum()),
         color_physics='Single physical trajectory; render_pair checks exact full state before/after each recoloring'))


def world(encoder, device):
    legacy = imports()
    import torch
    from omegaconf import OmegaConf
    from plan import load_model
    p = read(FRESH/'protocol.json')
    cp = Path(p['encoders'][encoder]['path'])
    cfg = OmegaConf.load(cp.parent.parent/'hydra.yaml')
    wm = load_model(cp, cfg, 1, device).eval()
    common = torch.load(p['reference']['path'], map_location='cpu', weights_only=False)
    wm.action_encoder = common['action_encoder'].to(device).eval()
    wm.proprio_encoder = common['proprio_encoder'].to(device).eval()
    wm.requires_grad_(False)
    for key, module in (('action', wm.action_encoder), ('proprio', wm.proprio_encoder)):
        assert legacy.state_hash(module) == p['reference']['module_hashes'][key]
    assert wm.num_hist == 3
    return wm, cfg


def inputs(b, color, cfg, device, count=32):
    import numpy as np
    import torch
    import hydra
    from scripts.transition_geometry.counterfactual import tensor_obs
    from datasets.pusht_dset import ACTION_MEAN, ACTION_STD
    transform = hydra.utils.instantiate(cfg.env.dataset.transform)
    history = np.broadcast_to(b['history'][:, color], (count, 3, 224, 224, 3)).copy()
    states = np.broadcast_to(b['history_states'], (count, 3, 7)).copy()
    obs = {k: v.to(device) for k, v in tensor_obs(history, states, transform).items()}
    a = np.concatenate([np.broadcast_to(b['history_actions'], (count, 2, 10)),
                        b['actions'][:count].reshape(count, 5, 10)], axis=1)
    aa = ((torch.tensor(a, dtype=torch.float32).reshape(count, -1, 2)-ACTION_MEAN)/ACTION_STD).reshape(count, 7, 10).to(device)
    return obs, aa, transform


def rollout(net, z, actions, mode):
    import torch
    from scripts.frozen_predictor_study import predictor_output
    predictions = []
    assert z.shape[1:] == (3, 404) and actions.shape[1:] == (7, 10)
    for k in range(5):
        p = predictor_output(net, z[:, -3:], mode)[:, -1, :394]
        predictions.append(p)
        if k < 4:
            z = torch.cat([z, torch.cat([p, actions[:, 3+k]], -1)[:, None]], 1)
    return torch.stack(predictions, 1)


def parity(wm, cfg, b, ci, device, count=2):
    import torch
    obs, aa, _ = inputs(b, ci, cfg, device, count)
    z = wm.encode(obs, aa[:, :3])[:, :, 0]
    act = wm.encode_act(aa)
    predicted = rollout(wm.predictor, z, act, wm.forward_mode)
    _, native = wm.rollout(obs, aa)
    assert native.shape[1] == 8
    expected = native[:, 3:, 0, :394]
    assert torch.allclose(predicted, expected, atol=1e-5, rtol=1e-5)
    return float((predicted-expected).abs().max())


def interface_gate():
    import numpy as np
    legacy = imports()
    import torch
    validate()
    wm, cfg = world('S7', 'cpu')
    b = dict(np.load(DEST/'bank/start_000.npz'))
    records = []
    with torch.no_grad():
        for mode in ('direct', 'residual'):
            wm.predictor = legacy.fresh(cfg, 0, 'cpu').eval().requires_grad_(False)
            wm.forward_mode = mode
            before = legacy.state_hash(wm)
            for ci, color in enumerate(COLORS):
                error = parity(wm, cfg, b, ci, 'cpu')
                records.append(dict(mode=mode, color=color, max_abs_error=error, horizons=5))
            assert legacy.state_hash(wm) == before
    save(DEST/'interface_gate.json', dict(state='passed', records=records,
          scope='Actual frozen S7/common interface, untrained fresh initialization; trained-checkpoint parity repeated at runtime for all12 fits/colors', weights_unchanged=True))


def features(wm, cfg, b, ci, device):
    import numpy as np
    import torch
    from scripts.transition_geometry.counterfactual import tensor_obs
    obs, aa, transform = inputs(b, ci, cfg, device)
    z = wm.encode(obs, aa[:, :3])[:, :, 0]
    act = wm.encode_act(aa)
    y = []
    # Bounded image batch, same physical boundary states as the paired renderer.
    for lo in range(0, 32, 4):
        future = tensor_obs(b['future'][lo:lo+4, :, ci], b['states'][lo:lo+4, 4::5], transform)
        future = {k: v.to(device) for k, v in future.items()}
        y.append(wm.encode(future, torch.zeros(4, 5, 10, device=device))[:, :, 0, :394])
    return dict(z=z.cpu().numpy(), action_embeddings=act.cpu().numpy(), y=torch.cat(y).cpu().numpy())


def metrics(pred, truth, initial):
    """One start, [candidate,time,coordinate]; centered along candidates only."""
    import numpy as np
    p, y, z = (np.asarray(a, dtype=np.float64) for a in (pred, truth, initial))
    assert p.shape == y.shape and p.ndim == 3 and z.shape == (p.shape[0], p.shape[2])
    assert all(np.isfinite(a).all() for a in (p, y, z))
    u, v = y-y.mean(0), p-p.mean(0)
    norms = np.linalg.norm(u, axis=-1)*np.linalg.norm(v, axis=-1)
    cosine = np.full(norms.shape, np.nan)
    valid = norms > 1e-12
    cosine[valid] = np.clip((u*v).sum(-1)[valid]/norms[valid], -1, 1)
    return dict(error=((p-y)**2).sum(-1), copy=((y-z[:, None])**2).sum(-1),
                response_error=((v-u)**2).sum(-1), response_true=(u*u).sum(-1),
                response_pred=(v*v).sum(-1), cosine=cosine)


def ratio(n, d):
    return None if d <= 1e-12 else float(n/d)


def aggregate(rows):
    import numpy as np
    sums = {k: sum(r[k] for r in rows) for k in ('error','copy','response_error','response_true','response_pred','count')}
    d = 384
    cos = [r['cosine'] for r in rows if r['cosine'] is not None]
    return dict(**sums, mse=sums['error']/(sums['count']*d), copy_mse=sums['copy']/(sums['count']*d),
                Q=ratio(sums['error'], sums['copy']), R=ratio(sums['response_error'], sums['response_true']),
                cosine=float(np.mean(cos)) if cos else None,
                amplitude_ratio=None if sums['response_true']<=1e-12 else float(np.sqrt(sums['response_pred']/sums['response_true'])),
                true_response_rms=float(np.sqrt(sums['response_true']/(sums['count']*d))),
                predicted_response_rms=float(np.sqrt(sums['response_pred']/(sums['count']*d))),
                true_candidate_variance=sums['response_true']/(sums['count']*d),
                predicted_candidate_variance=sums['response_pred']/(sums['count']*d),
                valid_starts=len(cos), valid_candidates=sum(r['valid_candidates'] for r in rows))


def csvwrite(path, rows):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'wt', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize():
    import numpy as np
    entries = read(DEST/'bank_manifest.json')['starts']
    candidate_rows, rows = [], []
    for fit in read(DEST/'protocol.json')['fit_ids']:
        encoder, mode, seedpart, _ = fit.split('_')
        for color in COLORS:
            for e in entries:
                sid = e['id']
                cache = dict(np.load(DEST/'features'/f'{encoder}_{color}_{sid:03d}.npz'))
                pred = np.load(DEST/'predictions'/f'{fit}_{color}_{sid:03d}.npz')['predicted']
                m = metrics(pred[..., :384], cache['y'][..., :384], cache['z'][:, -1, :384])
                for k in range(5):
                    ids = dict(fit=fit, encoder=encoder, mode=mode, seed=int(seedpart[4:]), n=8192, update=10000,
                               color=color, start=sid, episode=e['source']['episode'], model_step=k+1, simulator_controls=5*(k+1))
                    for i in range(32):
                        c = e['action_windows'][i]
                        candidate_rows.append(dict(**ids, candidate=i, train_episode=c['episode'], train_offset=c['offset'],
                            **{key: (float(val[i,k]) if np.isfinite(val[i,k]) else None) for key,val in m.items()}))
                    cos = m['cosine'][:, k]
                    rows.append(dict(**ids, **{key:float(val[:, k].sum()) for key,val in m.items() if key!='cosine'},
                        count=32, valid_candidates=int(np.isfinite(cos).sum()), cosine=float(np.nanmean(cos)) if np.isfinite(cos).any() else None,
                        proprio_embedding_mse=float(((pred[:,k,384:394]-cache['y'][:,k,384:394])**2).mean())))
    csvwrite(DEST/'per_candidate.csv.gz', candidate_rows)
    csvwrite(DEST/'per_start.csv', rows)
    clusters = sorted({r['episode'] for r in rows})
    draws = np.random.default_rng(SEED).choice(clusters, (2000, len(clusters)), replace=True)
    keys = sorted({(r['fit'],r['color'],r['model_step']) for r in rows})
    output, samples = [], {}
    for fit,color,k in keys:
        rr = [r for r in rows if (r['fit'],r['color'],r['model_step'])==(fit,color,k)]
        point = aggregate(rr)
        grouped = {c:[r for r in rr if r['episode']==c] for c in clusters}
        boot = [aggregate([r for c in draw for r in grouped[c]]) for draw in draws]
        samples[(fit,color,k)] = boot
        ci = {}
        for metric in ('mse','Q','R','cosine','amplitude_ratio'):
            vals = [a[metric] for a in boot if a[metric] is not None]
            ci[metric] = dict(low=float(np.quantile(vals,.025)) if vals else None,
                              high=float(np.quantile(vals,.975)) if vals else None, undefined=2000-len(vals))
        cumulative = aggregate([r for r in rows if r['fit']==fit and r['color']==color and r['model_step']<=k])
        output.append(dict(fit=fit,color=color,model_step=k,**point,ci=ci,
                           cumulative_Q=cumulative['Q'],cumulative_mse=cumulative['mse']))
    pairs = []
    for fit,color,k in keys:
        others = [(fit,'default',k,'Red-minus-Default')] if color=='redBlock' else []
        if fit.startswith('S7_'):
            others.append(('C7_'+fit[3:],color,k,'S7-minus-C7'))
        for f2,c2,k2,label in others:
            left = next(r for r in output if (r['fit'],r['color'],r['model_step'])==(fit,color,k))
            right = next(r for r in output if (r['fit'],r['color'],r['model_step'])==(f2,c2,k2))
            for metric in ('mse','Q','R','cosine','amplitude_ratio'):
                vals = [a[metric]-b[metric] for a,b in zip(samples[(fit,color,k)],samples[(f2,c2,k2)]) if a[metric] is not None and b[metric] is not None]
                pairs.append(dict(comparison=label,fit=fit,color=color,model_step=k,metric=metric,
                     difference=None if left[metric] is None or right[metric] is None else left[metric]-right[metric],
                     low=float(np.quantile(vals,.025)) if vals else None,high=float(np.quantile(vals,.975)) if vals else None,undefined=2000-len(vals)))
    save(DEST/'summaries.json',dict(metrics=output,paired_contrasts=pairs,trajectory_clusters=len(clusters),
         draws=2000,seed=SEED,warning='Conditional on two seed0 encoders and fixed action bank. Predictor initialization is not encoder training replication. No physical accuracy or closed-loop success inferred.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2,3,figsize=(14,8))
    for row,mode in enumerate(('direct','residual')):
        for col,metric in enumerate(('Q','R','cosine')):
            ax=axes[row,col]
            for encoder in ('S7','C7'):
                for color in COLORS:
                    for seed in range(3):
                        fit=f'{encoder}_{mode}_seed{seed}_n8192'
                        vals=[r for r in output if r['fit']==fit and r['color']==color]
                        ax.plot([r['model_step'] for r in vals],[r[metric] for r in vals],
                            color='tab:blue' if encoder=='S7' else 'tab:orange',ls='-' if color=='default' else '--',
                            alpha=.5,label=f'{encoder} {color}' if seed==0 else None)
            ax.set(title=f'{mode}: {metric}',xlabel='Model steps (5 controls/step)')
            ax.legend(fontsize=7)
    fig.tight_layout();fig.savefig(DEST/'curves.png',dpi=160);fig.savefig(DEST/'curves.pdf');plt.close(fig)


def pipeline():
    assert os.environ.get('OPEN_LOOP_SUPERVISOR_PID') == str(os.getppid())
    p = validate()
    assert read(DEST/'cpu_replay_gate.json')['state']=='passed'
    assert read(DEST/'interface_gate.json')['state']=='passed'
    import numpy as np
    legacy=imports()
    import torch
    entries=read(DEST/'bank_manifest.json')['starts']
    checkpoints={}
    for fit in p['fit_ids']:
        path=FRESH/'fits'/fit/'predictor_step10000.pt';done=read(path.parent/'complete.json')
        assert done['state']=='complete' and done['steps']==10000 and done['checkpoint_sha256']==digest(path)
        checkpoints[fit]=digest(path)
    provenance=dict(protocol_sha256=digest(DEST/'protocol.json'),bank_manifest_sha256=digest(DEST/'bank_manifest.json'),
                    checkpoint_sha256=checkpoints,fresh_protocol_sha256=digest(FRESH/'protocol.json'))
    save(DEST/'provenance.json',provenance)
    for e in entries:
        path=DEST/'bank'/f'start_{e["id"]:03d}.npz'
        if path.exists():
            assert read(path.with_suffix('.json'))['sha256']==digest(path)
        else:
            build_start(e)
        save(DEST/'progress.json',dict(stage='bank',start=e['id']))
    for folder in ('features','predictions'):
        (DEST/folder).mkdir(exist_ok=True)
    gates=[]
    with torch.no_grad():
        for encoder in ('S7','C7'):
            wm,cfg=world(encoder,'cuda:0')
            frozen_before={key:legacy.state_hash(getattr(wm,key)) for key in ('encoder','action_encoder','proprio_encoder')}
            for ci,color in enumerate(COLORS):
                for e in entries:
                    sid=e['id'];b=dict(np.load(DEST/'bank'/f'start_{sid:03d}.npz'))
                    start=time.monotonic()
                    a=features(wm,cfg,b,ci,'cuda:0')
                    torch.cuda.synchronize()
                    if encoder=='S7' and ci==0 and sid==0:
                        net=legacy.fresh(cfg,0,'cuda:0').eval()
                        ck=torch.load(FRESH/'fits'/p['fit_ids'][0]/'predictor_step10000.pt',map_location='cpu',weights_only=False)
                        net.load_state_dict(ck['predictor'])
                        pp=rollout(net,torch.tensor(a['z'],device='cuda'),torch.tensor(a['action_embeddings'],device='cuda'),'direct')
                        assert pp.shape==(32,5,394) and torch.isfinite(pp).all()
                        torch.cuda.synchronize();seconds=time.monotonic()-start
                        # Conservative: 60 encoder/start cells plus six predictors each, bank and summaries.
                        projected=seconds*60*2+read(DEST/'cpu_replay_gate.json')['projected_15_starts_seconds']+600
                        save(DEST/'gpu_benchmark.json',dict(seconds=seconds,projected_seconds=projected,cap_seconds=p['gpu_seconds'],peak_memory_bytes=torch.cuda.max_memory_allocated()))
                        assert projected < p['gpu_seconds']*.9, 'Benchmark exceeds reserved budget; partial artifacts preserved'
                        del net,pp
                    np.savez_compressed(DEST/'features'/f'{encoder}_{color}_{sid:03d}.npz',**a)
            for fit in [f for f in p['fit_ids'] if f.startswith(encoder+'_')]:
                cp=FRESH/'fits'/fit/'predictor_step10000.pt'
                payload=torch.load(cp,map_location='cpu',weights_only=False)
                fp=payload['protocol'];mode=fp['mode']
                assert fp['encoder']==encoder and fp['n']==8192 and fp['steps']==10000 and payload['step']==10000
                assert fit==f'{encoder}_{mode}_seed{fp["seed"]}_n8192'
                wm.predictor=legacy.fresh(cfg,fp['seed'],'cuda:0').eval()
                wm.predictor.load_state_dict(payload['predictor']);wm.predictor.requires_grad_(False);wm.forward_mode=mode
                before=legacy.state_hash(wm.predictor)
                for ci,color in enumerate(COLORS):
                    b=dict(np.load(DEST/'bank/start_000.npz'))
                    err=parity(wm,cfg,b,ci,'cuda:0')
                    gates.append(dict(fit=fit,color=color,native_all5_max_error=err))
                    for e in entries:
                        sid=e['id'];a=dict(np.load(DEST/'features'/f'{encoder}_{color}_{sid:03d}.npz'))
                        pred=rollout(wm.predictor,torch.tensor(a['z'],device='cuda'),torch.tensor(a['action_embeddings'],device='cuda'),mode)
                        assert torch.isfinite(pred).all()
                        np.savez_compressed(DEST/'predictions'/f'{fit}_{color}_{sid:03d}.npz',predicted=pred.cpu().numpy())
                    save(DEST/'progress.json',dict(stage='prediction',fit=fit,color=color))
                assert legacy.state_hash(wm.predictor)==before and digest(cp)==checkpoints[fit]
            for key,h in frozen_before.items():
                assert legacy.state_hash(getattr(wm,key))==h
            del wm
            torch.cuda.empty_cache()
    summarize()
    validate()
    outputs={str(f.relative_to(DEST)):digest(f) for folder in ('bank','features','predictions') for f in (DEST/folder).glob('*.npz')}
    save(DEST/'artifact_hashes.json',outputs)
    save(DEST/'technical_gates.json',dict(state='passed',native_parity=gates,weights_unchanged=True,no_teacher_forcing=True))
    save(DEST/'pipeline_complete.json',dict(state='complete',cells=24,horizons=5,starts=15,candidates=32))


def run():
    s=read(QUEUE/'jobs'/JOB/'status.json')
    assert os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1' and s['state']=='running'
    assert s['pid']==os.getppid() and str(s['gpu'])==os.environ.get('CUDA_VISIBLE_DEVICES')
    assert read(QUEUE/'jobs'/DEPENDENCY/'status.json')['state']=='complete'
    p=validate()
    with (DEST/'.run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (DEST/'execution.json').exists(), 'Previous attempt retained; no automatic retry'
        save(DEST/'execution.json',dict(started=time.time(),gpu=s['gpu'],budget_seconds=p['gpu_seconds']))
        start=time.monotonic()
        child=subprocess.Popen([PYTHON,str(DEST/'runner.py'),'pipeline'],cwd=LIVE,start_new_session=True,
                               env=dict(os.environ,OPEN_LOOP_SUPERVISOR_PID=str(os.getpid())))
        reason=None
        try:
            while child.poll() is None:
                elapsed=time.monotonic()-start
                size=sum(f.stat().st_size for f in DEST.rglob('*') if f.is_file())
                save(DEST/'budget_ledger.json',dict(seconds=elapsed,bytes=size))
                if elapsed>=p['gpu_seconds']-20 or size>=p['storage_bytes']-1024**3:
                    reason='budget_limit';break
                time.sleep(2)
        finally:
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait()
        save(DEST/'execution_result.json',dict(exit_code=child.returncode,reason=reason,seconds=time.monotonic()-start))
        assert child.returncode==0 and reason is None, 'Partial work preserved'
        assert read(DEST/'pipeline_complete.json')['state']=='complete'
        save(DEST/'complete.json',read(DEST/'pipeline_complete.json'))


def register():
    p=validate()
    for gate in ('cpu_replay_gate.json','interface_gate.json'):
        assert read(DEST/gate)['state']=='passed'
    jobs=[dict(id=JOB,family='fresh',priority=12000,command=[PYTHON,'-u',str(DEST/'runner.py'),'run'],cwd=str(LIVE),
        completion=str(DEST/'complete.json'),completion_kind='json_complete',depends=[DEPENDENCY],
        env={'ADAJEPA_QUEUE_OWNS_GPU':'1','SDL_VIDEODRIVER':'dummy','DATASET_DIR':'/home/jinwoo/adajepa-experiments/data_full'},
        authorization=p['authorization'])]
    immutable(QUEUE/'fresh_open_loop_5step_jobs.json',jobs)
    save(DEST/'registration.json',dict(state='queued',jobs=jobs,existing_jobs_changed=False,
         note='Waits for entire fresh job including36 fits and24 deployment cells. Dependency failure/budget stop blocks this job even if some fits exist.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['prepare','cpu-gate','interface-gate','pipeline','run','register'])
    args=parser.parse_args()
    {'prepare':prepare,'cpu-gate':cpu_gate,'interface-gate':interface_gate,'pipeline':pipeline,'run':run,'register':register}[args.mode]()
