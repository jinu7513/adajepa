"""Matched planner/adaptation matrix and one additional fine-tuning seed.

Owns only newly registered outputs. Existing GPU workers finish before these
workers acquire a reservation; existing validated results remain authoritative.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from scripts.factorial16 import OUT, DATA, SOURCE, TARGETS, active_row, sha256, train_command, run_command
from scripts.adaptation_gain import save, off_identity, DEST as OLD_OFF
from scripts.report_factorial16 import outcomes
from scripts.deploy_factorial16_all import result as original_on
from scripts.robustness_suite.deploy import result as noise_on, DEST as NOISE_QUEUE
from scripts.eval_baseline_shape_noise import command as base_command, target
from scripts.eval_c4567_adaptive_cem import result as cross_off
from scripts.eval_c5_c7_adaptive_ood import result as cross_ood_off

DEST = OUT / 'planner_adaptive_multiseed_20261201'
SEED1 = DEST / 'seed1'
CONDITIONS = ('default', 'redBlock', 'snp1', 'snp5', 'L')
CORE = ('C7', 'D7', 'C0', 'D0')
ORDER = CORE + ('C5', 'D5', 'C6', 'D6', 'C4', 'D4', 'C2', 'D2', 'C3', 'D3', 'C1', 'D1')
S7_OFF = OUT / 'transition_geometry_followup/20261201_v1/s7_off/status.json'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f'Registered protocol changed: {path}')
    else:
        save(path, value)


def register():
    DEST.mkdir(parents=True, exist_ok=True)
    # Concurrent worker startups may all register: one lock covers all manifests.
    with (DEST / '.register.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = read(OUT / 'manifest.json')
        rows0 = [active_row(r, OUT) for r in original]
        rows1 = []
        for name in CORE:
            row = copy.deepcopy(next(r for r in rows0 if r['id'] == name))
            row.update(seed=1, epochs=5, checkpoint_epochs=[3, 5], output=str(SEED1 / name))
            rows1.append(row)
        immutable(SEED1 / 'manifest.json', rows1)
        immutable(SEED1 / 'execution_protocol.json', dict(training_epochs=5, checkpoint_epochs=[3, 5],
                  deployment_epoch=5, reason='Additional training seed1 for D0/C0/C7/D7, common released initialization'))
        immutable(DEST / 'manifest.json', rows0 + rows1)
        immutable(DEST / 'protocol.json', dict(training_seeds=[0, 1], additional_seed_models=list(CORE),
            conditions=list(CONDITIONS), planners=['cem', 'gd'], adaptive=[False, True],
            epoch=5, episodes=50, evaluation_seed=100, corruption_seed=20261126,
            seed0_cells=320, seed1_cells=80, total_cells=400,
            training='Only four new seed1 fine-tunes; same released initialization/data/5 epochs. Seed changes sampling and stochastic training, not pretraining initialization.',
            gates='Evaluate fixed epoch5 regardless of gate; preserve selection diagnostic.',
            pairing='Matched task indices within each environment, including across training seeds. L uses real L replay goals.',
            budget='CEM200 candidates x10 iterations top30; GD Adam100 lr0.1. Horizon25, max20 replans, execute5. Not compute-matched.',
            adaptation='ON: predictor last layer+norm, one Adam step at5e-4, recent5. OFF: steps0/lr0. Encoder frozen. Reset each task.',
            scheduling='GPU1 after existing SNP/L queue and S7 OFF; GPU0/2 seed1 training after S workers release reservations, then join evaluation queue.'))
        sources = ['scripts/robustness_suite/expanded.py', 'train.py', 'plan.py',
                   'planning/adajepa.py', 'planning/adajepa_mpc.py', 'planning/gd.py',
                   'planning/cem.py', 'planning/image_corruption.py',
                   'conf/adajepa_plan_gd_pushobj.yaml', 'conf/adajepa_plan_cem_pushobj.yaml',
                   'conf/experiment/factorial16/base.yaml']
        immutable(DEST / 'source_hashes.json', {p: sha256(Path(p)) for p in sources})
        return rows0 + rows1


def jobs(rows):
    # Replication becomes eligible as soon as a seed1 checkpoint is ready.
    # Finish all four planner/adaptation cells in a condition before moving on.
    for seed in (1, 0):
        for name in ORDER:
            row = next((r for r in rows if r['seed'] == seed and r['id'] == name), None)
            if row is None:
                continue
            for condition in ('redBlock', 'snp5', 'L', 'default', 'snp1'):
                for planner in ('cem', 'gd'):
                    for adaptive in (False, True):
                        yield row, condition, planner, adaptive


def cell_path(row, condition, planner, adaptive):
    return DEST / 'evaluations' / f'seed{row["seed"]}' / row['id'] / condition / planner / ('on' if adaptive else 'off')


def identity(row, condition, planner, adaptive):
    selection = read(Path(row['output']) / 'selection.json')
    return dict(protocol='planner-adaptive-multiseed-v1', id=row['id'], training_seed=row['seed'],
        epoch=5, checkpoint_sha256=selection['checkpoint_metrics']['5']['sha256'],
        target_sha256=sha256(target('clean' if condition in ('default', 'redBlock') else condition)),
        condition=condition, shape='L' if condition == 'L' else 'T',
        episodes=50, evaluation_seed=100, planner=planner, adaptive=adaptive,
        adapt_steps=int(adaptive), adapt_lr=.0005 if adaptive else 0.,
        max_replans=20, horizon=25, execute_actions=5,
        optimizer_steps=100 if planner == 'gd' else 10,
        corruption_seed=20261126 if condition.startswith('snp') else None,
        original_gate_passed=selection['selected_epoch'] == 5)


def command(row, condition, planner, adaptive, output):
    cmd = base_command(row, 'clean' if condition in ('default', 'redBlock') else condition, output)
    cmd = [x for x in cmd if not x.startswith(('planner.adapt.steps=', 'planner.adapt.lr=', 'env_kwargs_override='))]
    cmd += [f'planner.adapt.steps={int(adaptive)}', f'planner.adapt.lr={.0005 if adaptive else 0.}',
            'planner.max_iter=20', 'env_kwargs_override=' + ('{color: Red}' if condition == 'redBlock' else 'null')]
    if planner == 'gd':
        cmd[3] = 'adajepa_plan_gd_pushobj'
        cmd += ['planner.sub_planner.opt_steps=100']
    return cmd


def result(row, condition, planner, adaptive):
    if not (Path(row['output']) / 'selection.json').exists():
        return None, None, 'waiting_for_training'
    v, p = None, None
    if row['seed'] == 0:
        if adaptive:
            if condition in ('default', 'redBlock'):
                v, p, _ = original_on(row, planner, condition)
            elif planner == 'cem':
                v, p, _ = noise_on(row, condition)
        elif condition in ('default', 'redBlock'):
            if row['id'] in ('D3', 'D5', 'D6', 'D7') and read(Path(row['output']) / 'selection.json')['selected_epoch'] == 5:
                p = OLD_OFF / row['id'] / planner / condition
                v = outcomes(p, expected=off_identity(row, planner))
            elif row['id'] in ('C4', 'C5', 'C6', 'C7') and planner == 'cem':
                v, p = cross_off(row, condition, False)
        elif row['id'] in ('C5', 'C7') and condition in ('snp5', 'L') and planner == 'cem':
            v, p, _ = cross_ood_off(row, condition, False)
    if v is not None:
        return v, p, 'reused'
    base = cell_path(row, condition, planner, adaptive)
    expected = identity(row, condition, planner, adaptive)
    for p in sorted(base.glob('attempt_*')):
        v = outcomes(p, expected=expected)
        if v is not None:
            return v, p, 'new'
    return None, base, 'pending'


def summarize(rows):
    with (DEST / '.report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cells, lookup = [], {}
        for row, c, p, a in jobs(rows):
            v, path, origin = result(row, c, p, a)
            cell = dict(training_seed=row['seed'], id=row['id'], condition=c, planner=p, adaptive=a,
                        successes=None if v is None else sum(v.values()), episodes=50, outcomes=v,
                        source=str(path) if path else None, origin=origin)
            cells.append(cell)
            if v is not None:
                lookup[row['seed'], row['id'], c, p, a] = v
        paired = []
        for row in rows:
            for c in CONDITIONS:
                for p in ('cem', 'gd'):
                    off = lookup.get((row['seed'], row['id'], c, p, False))
                    on = lookup.get((row['seed'], row['id'], c, p, True))
                    if off is not None and on is not None:
                        paired.append(dict(training_seed=row['seed'], id=row['id'], condition=c, planner=p,
                            gain_pp=2*(sum(on.values())-sum(off.values())),
                            on_only=sum(on[i] and not off[i] for i in on),
                            off_only=sum(off[i] and not on[i] for i in on)))
        payload = dict(completed=sum(c['successes'] is not None for c in cells), total=400,
                       reused=sum(c['origin'] == 'reused' for c in cells), cells=cells, adaptation_gains=paired,
                       updated_unix=time.time())
        save(DEST / 'results.json', payload)
        lines = ['# Planner / adaptive / training seed matrix', '',
                 f"Completed: {payload['completed']}/400; reused: {payload['reused']}.", '',
                 'Seed0: all16. Seed1: D0/C0/C7/D7, common released initialization,5 epochs. Evaluation seed100 fixed,50 tasks per cell. Missing results remain pending. CEM/GD have different compute budgets. Two training seeds are a replication check, not a precise estimate of training variability.', '',
                 '| Seed | Model | Condition | CEM OFF | CEM ON | GD OFF | GD ON |',
                 '|---|---|---|---:|---:|---:|---:|']
        for row in rows:
            for c in CONDITIONS:
                vs = [lookup.get((row['seed'], row['id'], c, p, a)) for p in ('cem', 'gd') for a in (False, True)]
                lines.append('| ' + ' | '.join([str(row['seed']), row['id'], c] +
                    ['pending' if v is None else f'{sum(v.values())}/50 ({2*sum(v.values())}%)' for v in vs]) + ' |')
        (DEST / 'report.md').write_text('\n'.join(lines)+'\n')
        return payload


def state(worker, status, **kwargs):
    save(DEST / f'{worker}_status.json', dict(state=status, updated_unix=time.time(), **kwargs))


def gpu_reservation(gpu, worker):
    lock = (OUT / f'.worker-gpu{gpu}.lock').open('a')
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            state(worker, 'waiting_for_existing_gpu_worker', gpu=gpu)
            time.sleep(30)
    while True:
        used = int(subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
        if used < 1000:
            return lock
        state(worker, 'waiting_for_idle_gpu', gpu=gpu, memory_used_mib=used)
        time.sleep(30)


def environment(gpu):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), DATASET_DIR=str(DATA.parent),
                WANDB_MODE='offline', SDL_VIDEODRIVER='dummy', OMP_NUM_THREADS='2',
                MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')


def verify_sources():
    for filename, digest in read(DEST / 'source_hashes.json').items():
        if sha256(Path(filename)) != digest:
            raise RuntimeError(f'Registered source changed while queued: {filename}')


def evaluate(rows, gpu, worker):
    if gpu == 1:
        for upstream in (NOISE_QUEUE / 'status.json', S7_OFF):
            while read(upstream).get('state') != 'complete':
                state(worker, 'waiting_for_existing_evaluations', upstream=str(upstream), details=read(upstream))
                if read(upstream).get('state') == 'failed':
                    raise RuntimeError(f'Upstream failed: {upstream}')
                time.sleep(30)
    with gpu_reservation(gpu, worker):
        verify_sources()
        env = environment(gpu)
        verified = set()
        while True:
            for row, c, p, a in jobs(rows):
                v, _, _ = result(row, c, p, a)
                if v is not None or not (Path(row['output']) / 'selection.json').exists():
                    continue
                # Existing queue owns these cells, including its pending jobs.
                if row['seed'] == 0 and p == 'cem' and a and c in ('snp1', 'snp5', 'L'):
                    continue
                base = cell_path(row, c, p, a)
                base.mkdir(parents=True, exist_ok=True)
                if (base / 'failed.json').exists():
                    continue
                with (base / '.lock').open('a') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        continue
                    if result(row, c, p, a)[0] is not None:
                        continue
                    expected = identity(row, c, p, a)
                    key = (row['seed'], row['id'])
                    if key not in verified:
                        assert sha256(Path(row['output']) / 'checkpoints/model_5.pth') == expected['checkpoint_sha256']
                        verified.add(key)
                    state(worker, 'evaluating', gpu=gpu, model=row['id'], seed=row['seed'], condition=c, planner=p, adaptive=a)
                    for attempt in range(1, 3):
                        path = base / f'attempt_{attempt}'
                        if path.exists():
                            continue  # Preserve failed/interrupted attempt artifacts.
                        cmd = command(row, c, p, a, path)
                        rc = run_command(cmd, path / 'eval.log', env)
                        if rc == 0 and outcomes(path, require_marker=False) is not None:
                            save(path / 'complete.json', expected)
                            break
                    else:
                        save(base / 'failed.json', dict(reason='Two failed/interrupted attempts; no success imputation', updated_unix=time.time()))
                    summarize(rows)
            summary = summarize(rows)
            if summary['completed'] == 400:
                state(worker, 'complete', gpu=gpu)
                return
            state(worker, 'waiting_for_remaining_cells', gpu=gpu, completed=summary['completed'],
                  failures=[str(p) for p in (DEST / 'evaluations').rglob('failed.json')])
            time.sleep(30)


def train_then_evaluate(rows, gpu, worker):
    names = ('C7', 'C0') if gpu == 0 else ('D7', 'D0')
    with gpu_reservation(gpu, worker):
        verify_sources()
        env = environment(gpu)
        for name in names:
            row = next(r for r in rows if r['seed'] == 1 and r['id'] == name)
            run = Path(row['output'])
            run.mkdir(parents=True, exist_ok=True)
            with (run / '.train.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if sha256(SOURCE) != row['initialization_sha256'] or sha256(TARGETS) != row['evaluation_targets_sha256']:
                    raise RuntimeError('Initialization or target file changed')
                for split, files in row['split_sha256'].items():
                    for filename, digest in files.items():
                        if sha256(DATA / split / filename) != digest:
                            raise RuntimeError(f'Dataset changed: {split}/{filename}')
                if not (run / 'training_complete.json').exists():
                    if shutil.disk_usage(DEST).free < 16*1024**3:
                        raise RuntimeError('Need16GiB free space before training')
                    state(worker, 'training', gpu=gpu, model=name, seed=1)
                    rc = run_command(train_command(row), run / 'train.log', env)
                    if rc or not all((run / f'checkpoints/model_{ep}.pth').exists() for ep in (3, 5)):
                        raise RuntimeError(f'Seed1 training failed: {name}')
                    save(run / 'training_complete.json', dict(seed=1, epoch=5, checkpoint_sha256=sha256(run / 'checkpoints/model_5.pth')))
                if not (run / 'selection.json').exists():
                    state(worker, 'selection_diagnostic', gpu=gpu, model=name, seed=1)
                    rc = run_command([sys.executable, '-m', 'scripts.select_factorial16', str(run)], run / 'selection.log', env)
                    if rc or '5' not in read(run / 'selection.json').get('checkpoint_metrics', {}):
                        raise RuntimeError(f'Seed1 selection failed: {name}')
                summarize(rows)
    evaluate(rows, gpu, worker)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['register', 'evaluate', 'train'])
    p.add_argument('--gpu', type=int, choices=[0, 1, 2], default=1)
    args = p.parse_args()
    rows = register()
    if args.mode == 'register':
        r = summarize(rows)
        print(json.dumps({k: r[k] for k in ('completed', 'total', 'reused')}))
        return
    if args.mode == 'train' and args.gpu == 1:
        p.error('Training uses GPU0/2 after existing S workers')
    worker = f'gpu{args.gpu}'
    with (DEST / f'.{worker}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            (train_then_evaluate if args.mode == 'train' else evaluate)(rows, args.gpu, worker)
        except Exception as exc:
            state(worker, 'failed', error=repr(exc))
            raise


if __name__ == '__main__':
    main()
