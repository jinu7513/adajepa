"""Manifest, training, and selected-checkpoint adaptive MPC for factorial16.

Run from repository root with the AdaJEPA Python environment.
"""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get('ADAJEPA_PUSHT_DATA', ROOT / 'data/pusht_noise'))
SOURCE = Path(os.environ.get('ADAJEPA_INITIAL_CHECKPOINT', ROOT / 'checkpoints/pusht_visual_shift/checkpoints/model_latest.pth'))
TARGETS = Path(os.environ.get('ADAJEPA_TARGETS', ROOT / 'data/pushobj_eval/val_T/plan_targets.pkl'))
OUT = Path(os.environ.get('ADAJEPA_OUTPUT_ROOT', ROOT / 'two_track_outputs/seed0_a5500/factorial16'))
COLORS = ('default', 'blue', 'green')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def manifest(output=OUT, seed=0, epochs=10, inverse_weight=0.1, sigreg_weight=0.01):
    if epochs != 10:
        raise ValueError('The registered factorial budget is 10 epochs')
    if not SOURCE.is_file() or not TARGETS.is_file():
        raise FileNotFoundError('Released checkpoint or paired MPC target file missing')
    for split in ('train', 'val'):
        for color in COLORS:
            if not (DATA / split / 'colors' / color / 'obses/episode_000.mp4').is_file():
                raise FileNotFoundError(f'Missing {split} {color} render')
    source_hash = sha256(SOURCE)
    split_hashes = {
        split: {name: sha256(DATA / split / name)
                for name in ('states.pth', 'rel_actions.pth', 'seq_lengths.pkl')}
        for split in ('train', 'val')
    }
    target_hash = sha256(TARGETS)
    records = []
    for prefix, appearance in (('D', 'default_only'), ('C', 'cross_window')):
        for n in range(8):
            record = dict(
                id=f'{prefix}{n}', appearance=appearance,
                forward='residual' if n & 1 else 'direct',
                inverse=bool(n & 2), sigreg=bool(n & 4),
                seed=seed, epochs=epochs, checkpoint_epochs=[3, 5, 10],
                initialization=str(SOURCE), initialization_sha256=source_hash,
                data_root=str(DATA), train_split=str(DATA / 'train'),
                validation_split=str(DATA / 'val'),
                split_sha256=split_hashes, evaluation_targets_sha256=target_hash,
                colors=list(COLORS), selection_colors=list(COLORS),
                test_colors=['default', 'redBlock'],
                frameskip=5, num_hist=3, num_pred=1, batch_size=32,
                encoder_lr=1e-5, predictor_lr=5e-4, action_encoder_lr=5e-4,
                inverse_weight=inverse_weight if n & 2 else 0.0,
                sigreg_weight=sigreg_weight if n & 4 else 0.0,
                output=str(output / f'{prefix}{n}'),
                evaluation_seed=100, evaluation_episodes_per_color=50,
            )
            records.append(record)
    assert len(records) == 16 and len({r['id'] for r in records}) == 16
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'manifest.json'
    encoded = json.dumps(records, indent=2) + '\n'
    if path.exists():
        if path.read_text() != encoded:
            raise ValueError('Immutable manifest differs; use a new output directory')
    else:
        pending = path.with_name(f'manifest.{os.getpid()}.tmp')
        pending.write_text(encoded)
        try:
            os.link(pending, path)
        except FileExistsError:
            if path.read_text() != encoded:
                raise ValueError('Concurrent launch registered a different manifest')
        finally:
            pending.unlink()
    return records


def train_command(row):
    run_dir = Path(row['output'])
    modes = {'default_only': 'default_only', 'cross_window': 'cross_window_random',
             'same_window_random': 'same_window_random'}
    color_mode = modes[row['appearance']]
    return [sys.executable, 'train.py', '--config-name', 'train',
            'env=pusht_cross_color', 'encoder=scratch_resnet_gem', 'predictor=vit',
            '+experiment/factorial16=base',
            f'training.initial_checkpoint={row["initialization"]}',
            f'training.seed={row["seed"]}',
            f'training.epochs={row["epochs"]}',
            f'training.checkpoint_epochs=[{",".join(map(str, row["checkpoint_epochs"]))}]',
            f'training.color_pair_mode={color_mode}',
            f'training.factorial_inverse_weight={row["inverse_weight"]}',
            f'training.factorial_sigreg_weight={row["sigreg_weight"]}',
            f'model.forward_mode={row["forward"]}',
            'env.dataset.validation_color_domain=null',
            '+wandb_project=adajepa_factorial16',
            f'+wandb_run_name=factorial16-{row["id"]}-seed{row["seed"]}',
            f'hydra.run.dir={run_dir}']


def active_row(row, output):
    override = output / 'execution_protocol.json'
    if not override.is_file():
        return row
    protocol = json.loads(override.read_text())
    budget = int(protocol['training_epochs'])
    checkpoints = protocol['checkpoint_epochs']
    if budget < 1 or budget > row['epochs'] or not checkpoints:
        raise ValueError('Invalid execution epoch budget')
    if max(checkpoints) != budget or protocol['deployment_epoch'] != budget:
        raise ValueError('Deployment epoch must match the execution budget')
    return dict(row, epochs=budget, checkpoint_epochs=checkpoints)


def selected_epoch(run_dir):
    path = run_dir / 'selection.json'
    if not path.is_file():
        raise FileNotFoundError(f'Select checkpoint without red first: {path}')
    epoch = json.loads(path.read_text())['selected_epoch']
    if epoch not in (3, 5, 10):
        raise ValueError('Unexpected selected epoch')
    return epoch


def evaluation_identity(row):
    run = Path(row['output'])
    epoch = selected_epoch(run)
    record = json.loads((run / 'selection.json').read_text())['checkpoint_metrics'][str(epoch)]
    return {'epoch': epoch, 'checkpoint_sha256': record['sha256'],
            'target_sha256': row['evaluation_targets_sha256'],
            'episodes': row['evaluation_episodes_per_color']}


def eval_command(row, condition):
    if condition not in ('default', 'redBlock'):
        raise ValueError(condition)
    run_dir = Path(row['output'])
    epoch = selected_epoch(run_dir)
    eval_dir = run_dir / 'eval' / condition
    return [sys.executable, 'plan.py', '--config-name', 'adajepa_plan_cem_pushobj',
            f'ckpt_base_path={run_dir}', f'model_epoch={epoch}',
            'goal_source=segments', f'eval_data_path={TARGETS}',
            f'seed={row["evaluation_seed"]}', f'n_evals={row["evaluation_episodes_per_color"]}',
            'planner.adapt.finetune_encoder=false',
            'planner.adapt.finetune_predictor=true', 'planner.adapt.last_layer_only=true',
            '+planner.adapt.probe_feedback=true', '+planner.adapt.pair_episode_rng=true',
            '+planner.save_replan_video=false',
            f'env_kwargs_override={"{color: Red}" if condition == "redBlock" else "null"}',
            '+wandb_logging=false', f'hydra.run.dir={eval_dir}']


def run_command(command, log, env):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        stream.write('COMMAND ' + json.dumps(command) + '\n')
        stream.flush()
        return subprocess.call(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('manifest', 'train', 'evaluate'))
    parser.add_argument('--id', default=None)
    parser.add_argument('--condition', choices=('default', 'redBlock'), default=None)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    args.output = args.output.resolve()
    rows = manifest(args.output)
    if args.command == 'manifest':
        print(args.output / 'manifest.json')
        return
    if not args.id:
        parser.error('--id is required')
    row = next((r for r in rows if r['id'] == args.id), None)
    if row is None:
        parser.error('Unknown ID')
    row = active_row(row, args.output)
    run_path = Path(row['output'])
    run_path.mkdir(parents=True, exist_ok=True)
    # Independent GPU workers can meet at a condition. Serialize each stage
    # and recheck completion after acquiring its lock.
    stage = args.command if args.command == 'train' else f'evaluate-{args.condition}'
    lock = (run_path / f'.{stage}.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    env = dict(os.environ, DATASET_DIR=str(DATA.parent), WANDB_MODE=os.environ.get('WANDB_MODE', 'offline'))
    if args.command == 'train':
        path = Path(row['output'])
        if all((path / f'checkpoints/model_{epoch}.pth').is_file() for epoch in row['checkpoint_epochs']):
            print('Already complete:', row['id'])
            return
        if shutil.disk_usage(args.output).free < 8 * 1024**3:
            raise RuntimeError('At least 8 GiB of free output storage is needed for training and checkpoints')
        rc = run_command(train_command(row), path / 'train.log', env)
        if rc == 0 and not all((path / f'checkpoints/model_{epoch}.pth').is_file()
                               for epoch in row['checkpoint_epochs']):
            raise RuntimeError(f'Missing epoch checkpoints in {path}')
    else:
        if not args.condition:
            parser.error('--condition is required')
        path = Path(row['output']) / 'eval' / args.condition
        command = eval_command(row, args.condition)
        if __package__:
            from .report_factorial16 import outcomes
        else:
            from report_factorial16 import outcomes
        marker = path / 'complete.json'
        expected = evaluation_identity(row)
        checkpoint = Path(row['output']) / 'checkpoints' / f'model_{expected["epoch"]}.pth'
        if sha256(checkpoint) != expected['checkpoint_sha256']:
            raise RuntimeError(f'Checkpoint changed after selection: {checkpoint}')
        if outcomes(path, expected=expected, episodes=expected['episodes']) is not None:
            return
        marker.unlink(missing_ok=True)
        (path / 'per_iter_logs.json').unlink(missing_ok=True)
        rc = run_command(command, path / 'eval.log', env)
        if rc == 0:
            if outcomes(path, require_marker=False, episodes=expected['episodes']) is None:
                raise RuntimeError(f'Incomplete MPC episode records in {path}')
            temporary = marker.with_suffix('.tmp')
            temporary.write_text(json.dumps(expected) + '\n')
            temporary.replace(marker)
    if rc:
        raise SystemExit(rc)


if __name__ == '__main__':
    main()
