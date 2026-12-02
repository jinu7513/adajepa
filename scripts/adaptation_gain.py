"""Bounded D7/D6/D5/D3 ON/OFF queue; reuse validated adaptive-ON artifacts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from scripts.factorial16 import OUT, ROOT, TARGETS, eval_command, evaluation_identity, run_command, sha256
from scripts.factorial16_gd import gd_command, identity as gd_identity
from scripts.report_factorial16 import outcomes

IDS = ('D7', 'D6', 'D3', 'D5')
DEST = OUT/'adaptation_gain'


def off_identity(row, planner):
    base = gd_identity(row) if planner == 'gd' else evaluation_identity(row)
    return dict(base, adaptation=False, adapt_steps=0, adapt_lr=0.0,
                planner=planner, protocol='adaptation-gain-v1')


def off_command(row, color, planner, output):
    cmd = (gd_command if planner == 'gd' else eval_command)(row, color)
    cmd = [x for x in cmd if not x.startswith('hydra.run.dir=')]
    return cmd + ['planner.adapt.steps=0', 'planner.adapt.lr=0.0', f'hydra.run.dir={output}']


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def summarize(rows):
    cells, curves, status = [], [], {}
    for row in rows:
        run = Path(row['output'])
        selection = run/'selection.json'
        if not selection.exists():
            status[row['id']] = 'waiting_for_selection'
            continue
        if json.loads(selection.read_text())['selected_epoch'] is None:
            status[row['id']] = 'ineligible_checkpoint'
            continue
        status[row['id']] = 'eligible'
        for planner in ('cem', 'gd'):
            ident = gd_identity(row) if planner == 'gd' else evaluation_identity(row)
            for color in ('default', 'redBlock'):
                on = outcomes(run/('eval_gd' if planner == 'gd' else 'eval')/color, expected=ident)
                off = outcomes(DEST/row['id']/planner/color, expected=off_identity(row, planner))
                cell = dict(id=row['id'], planner=planner, color=color,
                            on_successes=None if on is None else sum(on.values()),
                            off_successes=None if off is None else sum(off.values()), episodes=50)
                if on is not None and off is not None:
                    cell.update(gain_pp=2*(sum(on.values())-sum(off.values())),
                                on_only=sum(on[i] and not off[i] for i in on),
                                off_only=sum(off[i] and not on[i] for i in on),
                                paired_outcomes=[dict(task=i,on=on[i],off=off[i]) for i in on])
                cells.append(cell)
        probe = DEST/row['id']/'fixed_data_probe.json'
        if probe.exists():
            data = json.loads(probe.read_text())
            if data['checkpoint_sha256'] != evaluation_identity(row)['checkpoint_sha256']:
                raise RuntimeError('Probe checkpoint identity mismatch')
            for color in ('default', 'redBlock'):
                baseline = {r['window']:r['query_mse'] for r in data['records'] if r['color']==color and r['updates']==0}
                for step in (0,1,5,10):
                    recs = [r for r in data['records'] if r['color']==color and r['updates']==step]
                    curves.append(dict(id=row['id'],color=color,updates=step,n=len(recs),
                                       query_mse=statistics.mean(r['query_mse'] for r in recs),
                                       query_mse_reduction=statistics.mean(baseline[r['window']]-r['query_mse'] for r in recs)))
    interactions=[]
    for planner in ('cem','gd'):
        for color in ('default','redBlock'):
            gains={c['id']:c['gain_pp'] for c in cells if c['planner']==planner and c['color']==color and 'gain_pp' in c}
            for factor,other in [('residual','D6'),('inverse','D5'),('sigreg','D3')]:
                interactions.append(dict(planner=planner,color=color,factor=factor,comparison=f'D7-{other}',
                                         amplification_pp=gains['D7']-gains[other] if 'D7' in gains and other in gains else None))
    save(DEST/'results.json', dict(status=status,cells=cells,curves=curves,interactions=interactions))
    lines=['# Adaptive gain: D7 component ablation','',
           '50 paired tasks, training seed0. ON reused from validated existing runs. OFF changes only adaptation steps/lr. CEM and GD kept separate.',
           '', '| ID | Planner | Color | OFF | ON | ON minus OFF (pp) |','|---|---|---|---:|---:|---:|']
    for c in cells:
        count=lambda key: 'pending' if c[key] is None else f'{c[key]}/50'
        lines.append(f"| {c['id']} | {c['planner']} | {c['color']} | {count('off_successes')} | {count('on_successes')} | {c.get('gain_pp','pending')} |")
    lines += ['', '## Component amplification', '', '| Planner | Color | Component | Delta D7 minus delta ablation (pp) |','|---|---|---|---:|']
    for r in interactions:
        lines.append(f"| {r['planner']} | {r['color']} | {r['factor']} | {r['amplification_pp'] if r['amplification_pp'] is not None else 'pending'} |")
    lines += ['', '## Fixed-data query errors', '', '| ID | Color | Updates | Query MSE | Reduction from zero updates |','|---|---|---:|---:|---:|']
    for c in curves:
        lines.append(f"| {c['id']} | {c['color']} | {c['updates']} | {c['query_mse']:.6g} | {c['query_mse_reduction']:.6g} |")
    lines += ['', 'Status: '+json.dumps(status), '',
              'Ineligible models are excluded, never scored as zero. Missing comparisons remain unavailable. Query transitions never train the predictor; the shared boundary frame is context. Fixed-data curves reuse the same support, not online replay. These are descriptive one-training-seed results; lower probe error alone does not establish control benefit.', '']
    (DEST/'report.md').write_text('\n'.join(lines))


def wait_headroom(gpu):
    while True:
        used = int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
        if used < 4000:
            return
        time.sleep(60)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',type=int,default=1)
    parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    rows=json.loads((OUT/'manifest.json').read_text())
    rows=[next(r for r in rows if r['id']==id) for id in IDS]
    if args.report_only:
        summarize(rows)
        return
    lock=(DEST/'.worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.gpu),WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',
             OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    while True:
        pending=False
        for row in rows:
            run=Path(row['output']); selection=run/'selection.json'
            if not selection.exists():
                pending=True
                continue
            if json.loads(selection.read_text())['selected_epoch'] is None:
                continue
            expected=evaluation_identity(row)
            if sha256(run/'checkpoints'/f"model_{expected['epoch']}.pth") != expected['checkpoint_sha256']:
                raise RuntimeError('Checkpoint hash changed')
            if sha256(TARGETS) != expected['target_sha256']:
                raise RuntimeError('Evaluation targets changed')
            probe=DEST/row['id']/'fixed_data_probe.json'
            if not probe.exists():
                wait_headroom(args.gpu)
                save(DEST/'status.json',dict(state='running_probe',condition=row['id'],updated_unix=time.time()))
                print(f"Starting fixed-data probe {row['id']}",flush=True)
                rc=run_command([sys.executable,'-u','-m','scripts.probe_adaptation_gain',str(run),'--output',str(probe)],probe.with_suffix('.log'),env)
                if rc or not probe.exists():
                    raise RuntimeError(f'Probe failed: {probe}')
                summarize(rows)
            for planner in ('cem','gd'):
                for color in ('default','redBlock'):
                    path=DEST/row['id']/planner/color; identity=off_identity(row,planner)
                    if outcomes(path,expected=identity) is not None:
                        continue
                    wait_headroom(args.gpu)
                    path.mkdir(parents=True,exist_ok=True)
                    (path/'complete.json').unlink(missing_ok=True)
                    (path/'per_iter_logs.json').unlink(missing_ok=True)
                    print(f"Starting OFF {row['id']} {planner} {color}",flush=True)
                    save(DEST/'status.json',dict(state='running_off',condition=row['id'],planner=planner,color=color,updated_unix=time.time()))
                    rc=run_command(off_command(row,color,planner,path),path/'eval.log',env)
                    if rc or outcomes(path,require_marker=False) is None:
                        raise RuntimeError(f'OFF evaluation failed: {path}')
                    save(path/'complete.json',identity)
                    summarize(rows)
            for planner in ('cem','gd'):
                ident=gd_identity(row) if planner=='gd' else expected
                for color in ('default','redBlock'):
                    pending |= outcomes(run/('eval_gd' if planner=='gd' else 'eval')/color,expected=ident) is None
        summarize(rows)
        save(DEST/'status.json',dict(state='waiting_for_remaining_conditions' if pending else 'complete',updated_unix=time.time()))
        if not pending:
            return
        time.sleep(60)


if __name__=='__main__':
    try:
        main()
    except Exception as error:
        if not isinstance(error, BlockingIOError):
            save(DEST/'status.json',dict(state='failed',error=str(error),updated_unix=time.time()))
        raise
