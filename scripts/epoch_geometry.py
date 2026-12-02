"""CPU-only, immutable epoch capture and fixed-cohort geometry sidecar.

Run using the training project's Python environment. No training imports until
--project is on sys.path; no CUDA context, optimizer updates or model selection.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def capture(run, source=None):
    """Pin the atomic-save inode before loading; never label partial saves full."""
    import torch
    run = Path(run)
    source = Path(source) if source else run / 'checkpoints/model_latest.pth'
    if not source.exists():
        return None
    archive = run / 'epoch_archive'
    archive.mkdir(exist_ok=True)
    pinned = archive / f'.capture-{os.getpid()}.pth'
    try:
        os.link(source, pinned)
        checkpoint = torch.load(pinned, map_location='cpu', weights_only=False)
        if checkpoint.get('partial_batch') is not None:
            return None
        epoch = int(checkpoint['epoch'])
        target = archive / f'epoch_{epoch:03d}.pth'
        try:
            os.link(pinned, target)
        except FileExistsError:
            if digest(pinned) != digest(target):
                raise RuntimeError(f'Conflicting epoch identity: {target}; preserved original')
        return target
    finally:
        pinned.unlink(missing_ok=True)


def spectrum(x):
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean(0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    power = s ** 2 / max(len(x) - 1, 1)
    total = power.sum()
    p = power / total if total > 0 else power
    positive = p[p > 0]
    rank = float(np.exp(-(positive * np.log(positive)).sum())) if total > 0 else 0.0
    return dict(effective_rank=rank, covariance_trace=float(total),
                mean_squared_norm=float(np.sum(x.mean(0) ** 2)),
                covariance_eigenvalues=power.tolist(),
                topk_variance_fraction={str(k): float(p[:k].sum()) for k in [1,4,8,16,32,64,128] if k < len(x) and k <= x.shape[1]}), vt.T


def geometry(z, nxt, prediction, previous=None):
    import numpy as np
    observed = nxt-z
    predicted = prediction-z
    state, basis = spectrum(z)
    actual, _ = spectrum(observed)
    forecast, _ = spectrum(predicted)
    def ratio(a, b):
        return float(a / b) if b > 1e-20 else None
    copy = float(np.mean(observed ** 2))
    mse = float(np.mean((prediction-nxt) ** 2))
    result = dict(n=len(z), dimension=z.shape[1], max_centered_sample_rank=min(len(z)-1,z.shape[1]),
                  state=state, observed_transition=actual, predicted_transition=forecast,
                  prediction_mse=mse, copy_mse=copy,
                  prediction_over_copy=ratio(mse,copy),
                  prediction_over_target_variance=ratio(mse,np.var(nxt,axis=0).mean()),
                  R_observed={}, R_predicted={}, subspace_drift={})
    for k in [1,4,8,16,32,64,128]:
        if k >= len(z) or k > z.shape[1]:
            continue
        for label, delta in [('observed',observed),('predicted',predicted)]:
            result['R_'+label][str(k)] = ratio(np.sum((delta@basis[:,:k])**2),np.sum(delta**2))
        if previous is not None:
            cos = np.linalg.svd(previous[:,:k].T@basis[:,:k],compute_uv=False).clip(0,1)
            result['subspace_drift'][str(k)] = dict(mean_sin_squared=float(np.mean(1-cos**2)),
                principal_angles_degrees=np.rad2deg(np.arccos(cos)).tolist())
    return result, basis


def analyze(run, checkpoint, samples):
    import hydra
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from plan import load_model
    torch.set_num_threads(2)
    torch.manual_seed(20261202)
    np.random.seed(20261202)
    run, checkpoint = Path(run), Path(checkpoint)
    cfg_path = run / 'hydra.yaml'
    cfg = OmegaConf.load(cfg_path)
    model = load_model(checkpoint, cfg, cfg.num_action_repeat, 'cpu').eval()
    assert cfg.num_pred == 1 and model.concat_dim == 1
    transform = hydra.utils.instantiate(cfg.env.dataset.transform)
    path = Path(cfg.env.dataset.data_path)
    output = run / 'geometry'
    output.mkdir(exist_ok=True)
    epoch = int(checkpoint.stem.split('_')[-1])
    result = dict(protocol='epoch-geometry-v1', epoch=epoch, checkpoint_sha256=digest(checkpoint),
                  config_sha256=digest(cfg_path), analysis_sha256=digest(__file__),
                  device='cpu', split='train', colors={},
                  note='Descriptive fixed TRAIN cohort; pooled visual tokens; no probes, held-out evaluation or checkpoint selection. R uses uncentered transition energy; spectra use centered covariance.')
    arrays = {}
    past = sorted(output.glob('epoch_*.npz'))
    past = [p for p in past if int(p.stem.split('_')[-1]) < epoch]
    previous = np.load(past[-1]) if past else None
    result['previous_available_epoch'] = int(past[-1].stem.split('_')[-1]) if past else None
    for color in ['default','blue','green']:
        if cfg.env.name == 'point_maze_medium':
            from datasets.medium_color import MediumColorDataset
            ds = MediumColorDataset(path,'train',transform,[color],'default_only',0,cfg.normalize_action)
            # Use visual(color) explicitly: default_only pair_for otherwise forces default.
        else:
            from datasets.pusht_dset import FixedColorPushTDataset
            ds = FixedColorPushTDataset(data_path=str(path/'train'),color_domain=color,
                                       transform=transform,normalize_action=cfg.normalize_action)
        length = int((cfg.num_hist+1)*cfg.frameskip)
        valid = [i for i in range(len(ds)) if ds.get_seq_length(i) >= length]
        rng = np.random.default_rng(20261202)
        episodes = rng.choice(valid,samples,replace=samples>len(valid))
        items = [(int(i),int(rng.integers(ds.get_seq_length(i)-length+1))) for i in episodes]
        chunks = []
        with torch.inference_mode():
            for start in range(0,samples,8):
                observations, actions = [], []
                for i,t in items[start:start+8]:
                    ix = list(range(t,t+length,int(cfg.frameskip)))
                    if cfg.env.name == 'point_maze_medium':
                        obs = dict(visual=ds.visual(i,ix,color),proprio=ds.proprios[i,ix])
                    else:
                        obs,_,_,_ = ds.get_frames(i,ix)
                    observations.append(obs)
                    actions.append(ds.actions[i,t:t+length].reshape(cfg.num_hist+1,-1))
                obs = {k:torch.stack([o[k] for o in observations]) for k in ['visual','proprio']}
                z = model.encode(obs,torch.stack(actions))
                v = model.visual_only(z).float().mean(2)
                pred = model.visual_only(model.predict(z[:,:cfg.num_hist]))[:,-1].float().mean(1)
                chunks.append(np.stack([v[:,-2].numpy(),v[:,-1].numpy(),pred.numpy()]))
        features = np.concatenate(chunks,axis=1).astype(np.float64)
        metrics,basis = geometry(*features,previous=previous[color+'_basis'] if previous is not None else None)
        metrics['episode_start_pairs'] = items
        metrics['source_episode_ids'] = [int(ds.source_ids[i]) if hasattr(ds,'source_ids') else i for i,_ in items]
        result['colors'][color] = metrics
        arrays[color+'_basis'] = basis
        arrays[color+'_features'] = features
    if previous is not None:
        previous.close()
    # NPZ first, JSON last is the completion marker; retries reuse immutable input.
    tmp = output / f'.epoch_{epoch:03d}.npz'
    np.savez_compressed(tmp,**arrays)
    tmp.replace(output / f'epoch_{epoch:03d}.npz')
    atomic_json(output / f'epoch_{epoch:03d}.json',result)
    records = [json.loads(p.read_text()) for p in sorted(output.glob('epoch_*.json'))]
    summary = output / 'metrics.jsonl.tmp'
    summary.write_text(''.join(json.dumps({k:v for k,v in r.items() if k!='colors'} | {'colors':{c:{k:v for k,v in m.items() if k not in ['episode_start_pairs','source_episode_ids','state','observed_transition','predicted_transition']} | {name+'_rank':m[name]['effective_rank'] for name in ['state','observed_transition','predicted_transition']} for c,m in r['colors'].items()}})+'\n' for r in records))
    summary.replace(output / 'metrics.jsonl')


def watch(args):
    import torch
    torch.set_num_threads(2)
    state = Path(args.state)
    state.mkdir(parents=True,exist_ok=True)
    lock = open(state / '.lock','w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    seen, failures = {}, {}
    child = None
    while True:
        errors = []
        for run in args.runs:
            run = Path(run)
            sources = sorted((run/'checkpoints').glob('model_[0-9]*.pth'))
            sources += [run/'checkpoints/model_latest.pth']
            for source in sources:
                if not source.exists():
                    continue
                st = source.stat()
                identity = (st.st_ino,st.st_mtime_ns,st.st_size)
                if seen.get(str(source)) == identity:
                    continue
                try:
                    capture(run,source)
                    seen[str(source)] = identity
                except Exception as exc:
                    errors.append(f'{source}: {exc}')
        if child and child.poll() is not None:
            if child.returncode:
                failures[current] = time.time()+3600
            log.close()
            child = None
        if child is None:
            pending = [(str(run),str(cp)) for run in map(Path,args.runs) for cp in sorted((run/'epoch_archive').glob('epoch_*.pth'))
                       if not (run/'geometry'/f'{cp.stem}.json').exists() and failures.get(str(cp),0)<time.time()]
            if pending:
                run,current = pending[0]
                log = open(state / (Path(run).name+'_'+Path(current).stem+'.log'),'a')
                child = subprocess.Popen([sys.executable,__file__,'--project',args.project,'--analyze',current,'--runs',run,'--samples',str(args.samples)],stdout=log,stderr=subprocess.STDOUT)
        atomic_json(state/'status.json',dict(updated_unix=time.time(),pid=os.getpid(),
            analysis_pid=child.pid if child else None, active_checkpoint=current if child else None,
            runs=args.runs, errors=errors, retry_after=failures,
            archives={run:[p.name for p in sorted((Path(run)/'epoch_archive').glob('epoch_*.pth'))] for run in args.runs}))
        if args.once:
            return
        time.sleep(5)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',required=True)
    p.add_argument('--runs',nargs='+',required=True)
    p.add_argument('--state')
    p.add_argument('--analyze')
    p.add_argument('--samples',type=int,default=256)
    p.add_argument('--once',action='store_true')
    args=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ.setdefault('DATASET_DIR','/home/jinwoo/adajepa-experiments/data_full')
    sys.path.insert(0,args.project)
    if args.analyze:
        analyze(args.runs[0],args.analyze,args.samples)
    else:
        if not args.state:
            p.error('--state is required for the watcher')
        watch(args)

if __name__=='__main__':
    main()
