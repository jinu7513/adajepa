"""C7 CEM appearance-corruption deployment after the clean success gate."""

import argparse
import csv
import fcntl
import json
import os
import time
from pathlib import Path

from scripts.factorial16 import OUT, eval_command, evaluation_identity, run_command, sha256
from scripts.report_factorial16 import feedback_summary, outcomes, wilson


LEVELS = {'blur': 2.0, 'snp1': 0.01, 'snp5': 0.05}


def corruption_command(row, name, output):
    command = eval_command(row, 'default')
    command[-1] = f'hydra.run.dir={output}'
    return command + [f'ood_corruption={name}', f'ood_level={LEVELS[name]}',
                      '+corruption_seed=20261126']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=OUT)
    args = parser.parse_args()
    root = args.root.resolve()
    row = next(r for r in json.loads((root/'manifest.json').read_text()) if r['id'] == 'C7')
    run = Path(row['output'])
    expected = evaluation_identity(row)
    checkpoint = run/'checkpoints'/f'model_{expected["epoch"]}.pth'
    if sha256(checkpoint) != expected['checkpoint_sha256']:
        raise RuntimeError('Checkpoint hash changed')
    clean = {color: outcomes(run/'eval'/color, expected=expected)
             for color in ('default', 'redBlock')}
    if any(value is None or sum(value.values()) / len(value) <= .75
           for value in clean.values()):
        raise RuntimeError('Both default and red CEM must exceed 75 percent before this evaluation')
    records = []
    for name, level in LEVELS.items():
        output = run/'eval_ood'/name
        output.mkdir(parents=True, exist_ok=True)
        marker = output/'complete.json'
        identity = dict(expected, corruption=name, level=level, corruption_seed=20261126,
                        planner='cem', max_replans=20, base_color='default')
        with (output/'.run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            result = outcomes(output, expected=identity)
            if result is None:
                marker.unlink(missing_ok=True)
                for attempt in range(2):
                    (output/'per_iter_logs.json').unlink(missing_ok=True)
                    rc = run_command(corruption_command(row, name, output),
                                     output/'eval.log', dict(os.environ, WANDB_MODE='offline'))
                    result = outcomes(output, require_marker=False)
                    if rc == 0 and result is not None:
                        pending = output/'complete.tmp'
                        pending.write_text(json.dumps(identity, indent=2)+'\n')
                        pending.replace(marker)
                        break
                    result = None
                    if attempt == 0:
                        time.sleep(60)
            record = {'condition': name, 'level': level, 'successes': None,
                      'episodes': 50, 'ci95': None}
            if result is not None and marker.exists():
                successes = sum(result.values())
                record.update(successes=successes, ci95=wilson(50, successes),
                              feedback=feedback_summary(output, result))
            records.append(record)
        payload = {'checkpoint': identity['checkpoint_sha256'], 'epoch': expected['epoch'],
                   'planner': 'cem', 'clean_successes': {k: sum(v.values()) for k,v in clean.items()},
                   'rows': records,
                   'protocol': 'Default block with corrupted goal, initial and feedback images. Same task seed100, 50 tasks, predictor-only adaptation, horizon25 and max20 replans. SIGReg/inverse are offline losses only. SNP density is sampled independently for salt and pepper with replacement. Noise changes reproducibly across feedback calls.'}
        (run/'corruption_results.json').write_text(json.dumps(payload, indent=2)+'\n')
        with (run/'corruption_results.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=('condition','level','successes','episodes'))
            writer.writeheader()
            writer.writerows({key:r[key] for key in writer.fieldnames} for r in records)
        lines = ['# C7 appearance corruption evaluation', '', payload['protocol'], '',
                 '| Condition | Success | 95% Wilson interval |',
                 '|---|---:|---:|']
        for r in records:
            success = 'pending' if r['successes'] is None else f'{r["successes"]}/50'
            interval = 'pending' if r['ci95'] is None else f'{r["ci95"][0]:.1%}–{r["ci95"][1]:.1%}'
            lines.append(f'| {r["condition"]} | {success} | {interval} |')
        (run/'corruption_report.md').write_text('\n'.join(lines)+'\n')
    if any(r['successes'] is None for r in records):
        raise RuntimeError('Some corruption evaluations failed; inspect per-condition logs')


if __name__ == '__main__':
    main()
