"""Matched-task GD deployments for selected factorial checkpoints."""

import argparse
import csv
import fcntl
import json
import os
import time
from pathlib import Path

from scripts.factorial16 import OUT, ROOT, eval_command, evaluation_identity, run_command, sha256
from scripts.report_factorial16 import feedback_summary, outcomes, wilson


def gd_command(row, color):
    command = eval_command(row, color)
    command[3] = 'adajepa_plan_gd_pushobj'
    command[-1] = f'hydra.run.dir={Path(row["output"]) / "eval_gd" / color}'
    return command + ['planner.max_iter=20', 'planner.sub_planner.opt_steps=100']


def identity(row):
    return dict(evaluation_identity(row), planner='gd', max_replans=20,
                action_optimization_steps=100, horizon=25, action_lr=0.1,
                paired_episode_rng=True)


def evaluate(row, color):
    path = Path(row['output']) / 'eval_gd' / color
    path.mkdir(parents=True, exist_ok=True)
    expected = identity(row)
    checkpoint = Path(row['output']) / 'checkpoints' / f'model_{expected["epoch"]}.pth'
    if sha256(checkpoint) != expected['checkpoint_sha256']:
        raise RuntimeError('Selected checkpoint hash changed')
    with (path / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if outcomes(path, expected=expected) is not None:
            return
        (path / 'complete.json').unlink(missing_ok=True)
        env = dict(os.environ, WANDB_MODE='offline')
        for attempt in range(2):
            (path / 'per_iter_logs.json').unlink(missing_ok=True)
            rc = run_command(gd_command(row, color), path / 'eval.log', env)
            if rc == 0 and outcomes(path, require_marker=False) is not None:
                pending = path / 'complete.tmp'
                pending.write_text(json.dumps(expected, indent=2) + '\n')
                pending.replace(path / 'complete.json')
                return
            if attempt == 0:
                time.sleep(60)
        raise RuntimeError(f'GD deployment failed for {row["id"]} {color}')


def report(root, rows):
    comparisons, paired = [], []
    feedback = {}
    for row in rows:
        run = Path(row['output'])
        selection = run / 'selection.json'
        if not selection.exists() or json.loads(selection.read_text())['selected_epoch'] is None:
            continue
        for color in ('default', 'redBlock'):
            gd = outcomes(run / 'eval_gd' / color, expected=identity(row))
            cem = outcomes(run / 'eval' / color, expected=evaluation_identity(row))
            item = {'id': row['id'], 'environment': color, 'episodes': 50,
                    'gd_successes': sum(gd.values()) if gd is not None else None,
                    'cem_successes': sum(cem.values()) if cem is not None else None}
            if gd is not None:
                item['gd_ci95'] = wilson(50, sum(gd.values()))
                feedback.setdefault(row['id'], {})[color] = feedback_summary(run / 'eval_gd' / color, gd)
            if gd is not None and cem is not None:
                item['gd_minus_cem_rate'] = (sum(gd.values()) - sum(cem.values())) / 50
                item['gd_only_successes'] = sum(gd[i] and not cem[i] for i in gd)
                item['cem_only_successes'] = sum(cem[i] and not gd[i] for i in gd)
                paired.extend({'id': row['id'], 'environment': color, 'task': i,
                               'gd_success': gd[i], 'cem_success': cem[i]} for i in gd)
            comparisons.append(item)
    payload = {'comparisons': comparisons, 'paired_outcomes': paired, 'feedback': feedback,
               'protocol': 'Same checkpoint, tasks, seed100, horizon25, 20 replans and predictor-only adaptation. GD uses Adam100 at lr0.1, CEM uses 200 candidates x10, top30. Compute costs differ.'}
    with (root / '.gd-report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (root / 'gd_comparison.json').write_text(json.dumps(payload, indent=2) + '\n')
        with (root / 'gd_paired_outcomes.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=('id','environment','task','gd_success','cem_success'))
            writer.writeheader()
            writer.writerows(paired)
        lines = ['# GD and CEM deployment comparison', '', payload['protocol'], '',
                 '| Condition | Environment | CEM | GD | GD minus CEM |',
                 '|---|---|---:|---:|---:|']
        for item in comparisons:
            def count(key):
                return 'pending' if item[key] is None else f'{item[key]}/50'
            delta = item.get('gd_minus_cem_rate')
            effect = 'pending' if delta is None else f'{100*delta:+.0f} pp'
            lines.append(f'| {item["id"]} | {item["environment"]} | {count("cem_successes")} | {count("gd_successes")} | {effect} |')
        lines += ['', 'Paired task outcomes and GD feedback diagnostics are stored in the companion JSON and CSV. Differences are descriptive with one training seed. Earlier GD evaluations with 30 replans use a different budget.', '']
        (root / 'gd_comparison.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=OUT)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--color', choices=('default', 'redBlock'))
    args = parser.parse_args()
    rows = json.loads((args.root / 'manifest.json').read_text())
    while True:
        pending = False
        for row in rows:
            selection = Path(row['output']) / 'selection.json'
            if not selection.exists():
                pending = True
                continue
            if json.loads(selection.read_text())['selected_epoch'] is None:
                continue
            colors = (args.color,) if args.color else ('default', 'redBlock')
            for color in colors:
                try:
                    evaluate(row, color)
                except RuntimeError as error:
                    print(error, flush=True)
                    pending = True
                report(args.root, rows)
        if args.once or not pending:
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
