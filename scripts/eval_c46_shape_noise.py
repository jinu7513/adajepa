"""Complete the C4-C7 residual/inverse factorial in SNP5 and real L."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

from scripts.factorial16 import OUT, run_command, sha256
from scripts.adaptation_gain import save, wait_headroom
from scripts.eval_baseline_shape_noise import command, identity as base_identity, target, SHAPE_ROOT
from scripts.eval_c6_shape_noise import identity as c6_identity, DEST as C6_ROOT
from scripts.eval_c5_c7_adaptive_ood import result as prior_result
from scripts.report_factorial16 import outcomes

DEST = OUT / 'c4567_shape_noise'
JOBS = [('C6', 'snp5'), ('C6', 'L'), ('C4', 'snp5'), ('C4', 'L')]


def identity(row, condition):
    if row['id'] == 'C6':
        return c6_identity(row, condition)
    return dict(base_identity(row, condition), protocol='c46-shape-noise-v1', gate_exception=None)


def result(row, condition):
    if row['id'] in ('C5', 'C7'):
        values, path, _ = prior_result(row, condition, True)
        return values, path
    path = (C6_ROOT if row['id'] == 'C6' else DEST / row['id']) / condition
    return outcomes(path, expected=identity(row, condition)), path


def summarize(rows):
    cells = []
    lines = ['# C4-C7 SNP5 and real L factorial', '',
             'Epoch5, CEM adaptive ON, default color, 50 paired tasks per condition. '
             'All four models use SIGReg and cross-window training. C5/C7 results are reused with identity validation.', '',
             '| Model | SNP5 | Real L |', '|---|---:|---:|']
    for row in rows:
        display = []
        for condition in ('snp5', 'L'):
            values, path = result(row, condition)
            n = None if values is None else sum(values.values())
            cells.append(dict(id=row['id'], condition=condition, successes=n,
                              episodes=50, path=str(path), outcomes=values))
            display.append('pending' if n is None else f'{n}/50 ({2*n}%)')
        lines.append('| ' + row['id'] + ' | ' + ' | '.join(display) + ' |')
    lines += ['', 'SNP5 samples salt and pepper separately at0.05 with replacement. '
              'L changes geometry, physics and replay-generated goals. Pair tasks within conditions. '
              'One training seed; this ON-only experiment does not isolate adaptation gain.', '']
    save(DEST / 'results.json', dict(cells=cells))
    (DEST / 'report.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', default='1')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    all_rows = json.loads((OUT / 'manifest.json').read_text())
    rows = [next(r for r in all_rows if r['id'] == name) for name in ('C4', 'C5', 'C6', 'C7')]
    if args.report_only:
        summarize(rows)
        return
    with (DEST / '.worker.lock').open('a') as lock, (C6_ROOT / '.worker.lock').open('a') as c6_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(c6_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit = json.loads((SHAPE_ROOT / 'task_audit.json').read_text())
        assert sha256(target('clean')) == audit['source_sha256']
        assert sha256(target('L')) == audit['l_target_sha256']
        jobs = []
        for name, condition in JOBS:
            row = next(r for r in rows if r['id'] == name)
            expected = identity(row, condition)
            assert sha256(Path(row['output']) / 'checkpoints/model_5.pth') == expected['checkpoint_sha256']
            jobs.append(expected)
        save(DEST / 'protocol.json', dict(jobs=jobs, gpu=args.gpu,
             scheduling='One additional sequential worker on GPU1, sharing with existing small deployment; headroom checked before each job. C6 worker lock prevents duplicate runs.'))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, WANDB_MODE='offline',
                   SDL_VIDEODRIVER='dummy', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        summarize(rows)
        for name, condition in JOBS:
            row = next(r for r in rows if r['id'] == name)
            values, path = result(row, condition)
            if values is not None:
                continue
            save(DEST / 'status.json', dict(state='waiting_for_gpu', job=f'{name}/{condition}', updated_unix=time.time()))
            wait_headroom(args.gpu)
            path.mkdir(parents=True, exist_ok=True)
            save(DEST / 'status.json', dict(state='running', job=f'{name}/{condition}', updated_unix=time.time()))
            if name == 'C6':
                save(C6_ROOT / 'status.json', dict(state='running', condition=condition, owner='c46_shape_noise', updated_unix=time.time()))
            cmd = command(row, condition, path) + ['planner.max_iter=20']
            print('Starting', name, condition, flush=True)
            for attempt in range(2):
                (path / 'complete.json').unlink(missing_ok=True)
                (path / 'per_iter_logs.json').unlink(missing_ok=True)
                rc = run_command(cmd, path / 'eval.log', env)
                if rc == 0 and outcomes(path, require_marker=False) is not None:
                    save(path / 'complete.json', identity(row, condition))
                    break
            else:
                raise RuntimeError(f'{name}/{condition} failed after two attempts')
            summarize(rows)
        save(DEST / 'status.json', dict(state='complete', updated_unix=time.time()))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        if not isinstance(exc, BlockingIOError):
            save(DEST / 'status.json', dict(state='failed', error=str(exc), updated_unix=time.time()))
        raise
