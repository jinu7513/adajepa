"""Bounded evaluation-seed repetition of existing joint PushT checkpoints.

No training. Queue registration is separate from preparation; immutable inputs,
exclusive queue-owned GPU admission, and terminal 50-task validation are required.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import shutil
import subprocess
import sys
import time

LIVE = Path('/home/jinwoo/adajepa-two-track')
FACTORIAL = LIVE / 'two_track_outputs/seed0_a5500/factorial16'
QUEUE = Path('/home/jinwoo/adajepa-visual-robustness/long_training_20261202')
DEST = FACTORIAL / 'joint_ood_deployment_seeds_20261205'
PYTHON = '/home/jinwoo/.venvs/adajepa/bin/python'
TARGETS = Path('/home/jinwoo/adajepa-experiments/data/pushobj_eval/val_T/plan_targets.pkl')
MODELS = ('D0', 'D7', 'S7', 'C7')
SEEDS = (100, 101, 102, 103, 104)
COLORS = ('snp1', 'snp5', 'L')
L_TARGETS = FACTORIAL / 'C7/shape_L_study/L_segments.pkl'

def target(condition):
    return L_TARGETS if condition == 'L' else TARGETS
SETTINGS = {
    'n_evals': 50, 'model_epoch': 5, 'goal_source': 'segments',
    'planner.max_iter': 20, 'planner.n_taken_actions': 5,
    'planner.adapt.steps': 1, 'planner.adapt.lr': .0005,
    'planner.adapt.optimizer': 'adam', 'planner.adapt.finetune_every': 1,
    'planner.adapt.replay_buffer': 'recent5',
    'planner.adapt.finetune_encoder': False, 'planner.adapt.finetune_predictor': True,
    'planner.adapt.last_layer_only': True,
    'planner.sub_planner.horizon': 25, 'planner.sub_planner.topk': 30,
    'planner.sub_planner.num_samples': 200, 'planner.sub_planner.opt_steps': 10,
    'planner.sub_planner.var_scale': 1, 'planner.reuse_actions': True,
    'objective.alpha': 1, 'objective.base': 2, 'objective.mode': 'staged',
}

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)

def immutable(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f'Immutable content differs: {path}')
    else:
        save(path, value)

def terminal_outcomes(path):
    """Reject missing samples, step gaps, premature failures and summary mismatch."""
    path = Path(path); latest = {}
    for line in (path / 'per_iter_logs.json').read_text().splitlines():
        r = json.loads(line); i = int(r['sample_idx'])
        previous = latest.get(i)
        if type(r['success']) is not bool or r['step'] != (previous['step'] + 1 if previous else 1):
            raise ValueError('Invalid success type or discontinuous replans')
        if previous and previous['success']:
            raise ValueError('Records after terminal success')
        if not 1 <= r['step'] <= 20:
            raise ValueError('Replan budget exceeded')
        latest[i] = r
    if sorted(latest) != list(range(50)):
        raise ValueError('Expected exactly 50 task outcomes')
    if any(not r['success'] and r['step'] != 20 for r in latest.values()):
        raise ValueError('Nonterminal failure')
    final = [json.loads(x) for x in (path / 'logs.json').read_text().splitlines() if x.strip()]
    final = [r for r in final if 'final_eval/success_rate' in r]
    successes = sum(r['success'] for r in latest.values())
    if not final or abs(final[-1]['final_eval/success_rate'] - successes / 50) > 1e-6:
        raise ValueError('Final success summary mismatch')
    return {i: latest[i]['success'] for i in range(50)}

def task_indices(n, seed):
    if n < 50:
        raise ValueError('Insufficient target segments')
    return random.Random(seed).sample(list(range(n)), 50)

def physical_targets(path):
    import numpy as np
    with Path(path).open('rb') as f:
        d = pickle.load(f)
    arrays = [np.asarray(d[k], dtype='<f8') for k in ['state_0', 'state_g']]
    if any(a.shape != (50, 7) or not np.isfinite(a).all() for a in arrays):
        raise ValueError('Invalid physical target arrays')
    return hashlib.sha256(b''.join(a.tobytes() for a in arrays)).hexdigest()

def command(run, color, seed, output):
    if color not in COLORS or seed not in SEEDS:
        raise ValueError('Unregistered evaluation domain/seed')
    args = [PYTHON, 'plan.py', '--config-name', 'adajepa_plan_cem_pushobj',
            f'ckpt_base_path={run}', f'eval_data_path={target(color)}', f'seed={seed}']
    for k, v in SETTINGS.items():
        value = str(v).lower() if isinstance(v, bool) else str(v)
        args.append(f'{k}={value}')
    args += ['+planner.adapt.probe_feedback=true', '+planner.adapt.pair_episode_rng=true',
             '+planner.save_replan_video=false', '+wandb_logging=false',
             'env_kwargs_override=null',
             f'hydra.run.dir={output}']
    if color in ('snp1', 'snp5'):
        args += [f'ood_corruption={color}', f'ood_level={.01 if color == "snp1" else .05}', '+corruption_seed=20261126']
    return args

def prepare(public_root):
    """Audit and freeze a protocol without queue registration or GPU inference."""
    from omegaconf import OmegaConf
    import numpy as np
    public_root = Path(public_root)
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        originals = read(FACTORIAL / 'manifest.json') + read(FACTORIAL / 'same_window_controls/manifest.json')
        rows = {m: next(r for r in originals if r['id'] == m) for m in MODELS}
        source_csv = public_root / 'docs/research/research_status_2026-12-02/deployment_cells.csv'
        refs = [r for r in csv.DictReader(source_csv.open()) if r['model'] in MODELS
                and r['condition'] in COLORS and r['source'] and r['successes'] != '' and r['training_seed'] == '0'
                and r['planner'] == 'cem' and r['adaptive'] == 'True']
        assert len(refs) == 12
        with TARGETS.open('rb') as f:
            bank = pickle.load(f)
        with L_TARGETS.open('rb') as f:
            lbank = pickle.load(f)
        assert len(lbank['segments']) == len(bank['segments'])
        assert all(a['ep_idx']==b['ep_idx'] and a['offset']==b['offset'] and b['shape']=='L' for a,b in zip(bank['segments'],lbank['segments']))
        tasks = {}
        for seed in SEEDS:
            ids = task_indices(len(bank['segments']), seed)
            tasks[str(seed)] = [dict(task=i, segment_index=j,
                                    episode=int(bank['segments'][j]['ep_idx']),
                                    offset=int(bank['segments'][j]['offset']),
                                    rollout_and_planner_seed=seed*i+1) for i, j in enumerate(ids)]
        pinned = {str(TARGETS): digest(TARGETS), str(L_TARGETS): digest(L_TARGETS)}
        for folder in ['planning', 'models', 'env']:
            for p in (LIVE / folder).rglob('*.py'):
                pinned[str(p)] = digest(p)
        for rel in ['plan.py', 'evaluator.py', 'preprocessor.py', 'utils.py',
                    'conf/adajepa_plan_cem_pushobj.yaml']:
            p = LIVE / rel
            if p.exists(): pinned[str(p)] = digest(p)
        reused = []
        physical_reference = {}
        for r in refs:
            path = Path(r['source']); marker = read(path / 'complete.json')
            cfg = OmegaConf.load(path / '.hydra/config.yaml')
            for k, v in SETTINGS.items():
                assert OmegaConf.select(cfg, k) == v, (r['model'], k)
            assert cfg.seed == 100 and OmegaConf.select(cfg, 'planner.adapt.pair_episode_rng') is True
            assert str(cfg.eval_data_path) == str(target(r['condition']))
            assert not OmegaConf.select(cfg, 'env_kwargs_override')
            if r['condition'].startswith('snp'):
                assert cfg.ood_corruption == r['condition']
                assert cfg.ood_level == (.01 if r['condition']=='snp1' else .05)
                assert cfg.corruption_seed == 20261126
            else:
                assert OmegaConf.select(cfg, 'ood_corruption') in (None, 'none')
            run = Path(rows[r['model']]['output']); cp = run / 'checkpoints/model_5.pth'
            selection = read(run / 'selection.json')
            h = digest(cp)
            assert marker['epoch'] == 5 and marker['episodes'] == 50
            assert h == marker['checkpoint_sha256'] == selection['checkpoint_metrics']['5']['sha256']
            assert marker['target_sha256'] == pinned[str(target(r['condition']))]
            for p in [cp, run/'hydra.yaml', run/'selection.json']:
                pinned[str(p)] = digest(p)
            values = terminal_outcomes(path)
            assert sum(values.values()) == int(float(r['successes']))
            th = physical_targets(path/'plan_targets.pkl')
            if r['condition'] not in physical_reference: physical_reference[r['condition']] = th
            assert th == physical_reference[r['condition']], 'Existing seed100 target mismatch'
            reused.append(dict(model=r['model'], color=r['condition'], evaluation_seed=100,
                               path=str(path), marker_sha256=digest(path/'complete.json'),
                               physical_targets_sha256=th, successes=sum(values.values()),
                               outcomes=values))
        cells = []
        for seed in SEEDS[1:]:
            for model in MODELS:
                for color in COLORS:
                    cid = f'pusht_ood_seed{seed}_{model}_{color}'
                    output = DEST/'evaluations'/f'seed{seed}'/model/color
                    run = rows[model]['output']
                    cells.append(dict(id=cid, model=model, color=color, evaluation_seed=seed,
                                      training_seed=0, output=str(output), model_run=run,
                                      command=command(run, color, seed, output)))
        protocol = dict(protocol='joint-pusht-ood-evaluation-seeds-v1', models=list(MODELS),
                        evaluation_seeds=list(SEEDS), training_seed=0, epoch=5,
                        settings=SETTINGS, colors=list(COLORS), tasks=tasks,
                        unique_segments=len({t['segment_index'] for ts in tasks.values() for t in ts}),
                        unique_source_episodes=len({t['episode'] for ts in tasks.values() for t in ts}),
                        repeated_tasks_note='250 evaluations per model/color; segment overlap across seeds is retained; cluster by source episode for task uncertainty. Seeds alter sampled segments/order and per-task RNG. Not training replication.',
                        reused=reused, cells=cells, pinned_files=pinned,
                        runner_sha256=digest(__file__), source_registry_sha256=digest(source_csv))
        immutable(DEST/'protocol.json', protocol)
        runner = DEST/'runner.py'
        if runner.exists(): assert digest(runner) == protocol['runner_sha256']
        else: shutil.copyfile(__file__, runner)
        report()
        return protocol

def register():
    protocol = read(DEST/'protocol.json')
    assert digest(DEST/'runner.py') == protocol['runner_sha256']
    jobs = []
    for i, cell in enumerate(protocol['cells']):
        jobs.append(dict(id=cell['id'], family='separation', kind='deployment', priority=100+i,
                         command=[PYTHON, '-u', str(DEST/'runner.py'), 'run', '--cell', cell['id']],
                         cwd=str(LIVE), completion=str(Path(cell['output'])/'complete.json'),
                         completion_kind='json_complete', env={'ADAJEPA_QUEUE_OWNS_GPU': '1',
                         'DATASET_DIR': '/home/jinwoo/adajepa-experiments/data_full'}, depends=[],
                         authorization='User requested five deployment seeds of existing joint models; no training. D0/D7/S7/C7 SNP1/SNP5/real L CEM predictor-adaptive ON; December5 explicit user request.'))
    immutable(QUEUE/'pusht_ood_evaluation_seeds_jobs.json', jobs)
    return jobs

def validate_inputs(protocol):
    if digest(__file__) != protocol['runner_sha256']:
        raise RuntimeError('Runner identity changed')
    for path, h in protocol['pinned_files'].items():
        if digest(path) != h:
            raise RuntimeError('Pinned input changed: '+path)

def report():
    with (DEST/'.report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = read(DEST/'protocol.json'); cells = []
        for r in p['reused']:
            cells.append(dict(model=r['model'], color=r['color'], evaluation_seed=100,
                              state='complete', origin='reused', successes=r['successes'], path=r['path']))
        for c in p['cells']:
            marker = Path(c['output'])/'complete.json'
            if marker.exists():
                m = read(marker)
                assert m['protocol_sha256'] == digest(DEST/'protocol.json')
                n = sum(terminal_outcomes(c['output']).values())
                assert m['episodes']==50 and m['successes']==n
                state = 'complete'
            else:
                q = QUEUE/'jobs'/c['id']/'status.json'
                state = read(q)['state'] if q.exists() else 'pending'; n = None
            cells.append(dict(model=c['model'], color=c['color'], evaluation_seed=c['evaluation_seed'],
                              state=state, origin='new', successes=n, path=c['output']))
        save(DEST/'results.json', dict(updated=time.time(), completed=sum(c['state']=='complete' for c in cells),total=60,cells=cells))
        lines=['# Joint PushT SNP1/SNP5/L deployment seed repetitions', '', 'One fixed joint-training seed; five evaluation seeds. Each cell has50 tasks. Missing outcomes are not zeros.', '', '|Model|Color|100|101|102|103|104|','|---|---|---:|---:|---:|---:|---:|']
        for model in MODELS:
            for color in COLORS:
                rr=[next(c for c in cells if c['model']==model and c['color']==color and c['evaluation_seed']==s) for s in SEEDS]
                lines.append('|'+model+'|'+color+'|'+'|'.join(str(c['successes'])+'/50' if c['state']=='complete' else c['state'] for c in rr)+'|')
        (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')

def run(cid):
    protocol = read(DEST/'protocol.json')
    cell = next(c for c in protocol['cells'] if c['id'] == cid)
    # This runner must be a direct child of the exclusive shared queue worker.
    if os.environ.get('ADAJEPA_QUEUE_OWNS_GPU') != '1':
        raise RuntimeError('Exclusive queue admission required')
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES')
    if gpu not in ('0','1','2'): raise RuntimeError('Missing assigned GPU')
    state = read(QUEUE/'jobs'/cid/'status.json')
    if state.get('state')!='running' or state.get('pid') != os.getppid() or str(state.get('gpu'))!=gpu:
        raise RuntimeError('Queue parent/assignment mismatch')
    validate_inputs(protocol)
    output = Path(cell['output']); output.mkdir(parents=True, exist_ok=True)
    with (output/'.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (output/'complete.json').exists():
            assert read(output/'complete.json')['protocol_sha256']==digest(DEST/'protocol.json')
            terminal_outcomes(output); return
        if any(p.name != '.run.lock' for p in output.iterdir()):
            raise RuntimeError('Prior partial output preserved; inspect before any retry')
        started = time.time()
        save(output/'execution.json', dict(cell=cell, protocol_sha256=digest(DEST/'protocol.json'), started=started,gpu=gpu))
        with (output/'eval.log').open('w') as log:
            rc = subprocess.run(cell['command'], cwd=LIVE, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT).returncode
        if rc: raise RuntimeError(f'Planner failed rc={rc}; output preserved')
        values = terminal_outcomes(output)
        validate_inputs(protocol)
        th = physical_targets(output/'plan_targets.pkl')
        paired = DEST/'paired_targets'/f"seed{cell['evaluation_seed']}_{cell['color']}.json"
        paired.parent.mkdir(exist_ok=True)
        with (paired.parent/'.lock').open('a') as pl:
            fcntl.flock(pl,fcntl.LOCK_EX)
            immutable(paired, dict(evaluation_seed=cell['evaluation_seed'],condition=cell['color'],physical_targets_sha256=th))
        save(output/'complete.json', dict(state='complete',protocol_sha256=digest(DEST/'protocol.json'),
             model=cell['model'], color=cell['color'], training_seed=0, evaluation_seed=cell['evaluation_seed'],epoch=5,
             checkpoint_sha256=protocol['pinned_files'][str(Path(cell['model_run'])/'checkpoints/model_5.pth')],
             target_sha256=protocol['pinned_files'][str(target(cell['color']))],physical_targets_sha256=th,
             episodes=50,successes=sum(values.values()),elapsed_seconds=time.time()-started))
    report()

if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','register','run','report'])
    p.add_argument('--public-root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--cell')
    a=p.parse_args()
    if a.mode=='prepare':
        d=prepare(a.public_root); print(json.dumps(dict(prepared=len(d['cells']),reused=len(d['reused']),unique_segments=d['unique_segments'],unique_source_episodes=d['unique_source_episodes'])))
    elif a.mode=='register':print('Registered',len(register()),'evaluation cells; no training')
    elif a.mode=='report':report()
    else:run(a.cell)
