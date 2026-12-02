"""Evaluate all epoch5 models, retaining gate failures as a diagnostic attribute.

Selected models remain owned by existing CEM/GD workers. This worker fills
rejected-model cells, reuses the matched D0 clean baseline, and aggregates all64.
"""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import time

from scripts.factorial16 import OUT, TARGETS, evaluation_identity, run_command, sha256
from scripts.factorial16_gd import identity as gd_identity
from scripts.eval_baseline_shape_noise import command as baseline_command, result as baseline_result
from scripts.adaptation_gain import save, wait_headroom
from scripts.report_factorial16 import outcomes, wilson, marginal_contrasts

DEST = OUT / 'deployment_all16'


def selection(row):
    p = Path(row['output']) / 'selection.json'
    return json.loads(p.read_text()) if p.exists() else None


def identity(row, planner, color):
    if planner not in ('cem', 'gd') or color not in ('default', 'redBlock'):
        raise ValueError((planner, color))
    s = selection(row)
    return dict(protocol='all16-fixed-epoch5-v1', id=row['id'], epoch=5,
                checkpoint_sha256=s['checkpoint_metrics']['5']['sha256'],
                target_sha256=row['evaluation_targets_sha256'], episodes=50, seed=100,
                planner=planner, color=color, adaptive=True, adapt_steps=1, adapt_lr=.0005,
                max_replans=20, horizon=25, action_optimization_steps=100 if planner=='gd' else 10,
                original_gate_passed=s['selected_epoch']==5,
                gate_exception='User requested deployment ablation of all16 conditions')


def command(row, planner, color, output):
    # Reuse the tested fixed-epoch command; it does not consult selected_epoch.
    cmd = baseline_command(row, 'clean', output)
    cmd = [x for x in cmd if not x.startswith('env_kwargs_override=')]
    cmd += [f'env_kwargs_override={"{color: Red}" if color=="redBlock" else "null"}',
            'planner.max_iter=20']
    if planner == 'gd':
        cmd[3] = 'adajepa_plan_gd_pushobj'
        cmd += ['planner.sub_planner.opt_steps=100']
    return cmd


def result(row, planner, color):
    s = selection(row)
    if s is None:
        return None, None, 'waiting_for_training_and_selection'
    if s['selected_epoch'] == 5:
        path = Path(row['output']) / ('eval' if planner=='cem' else 'eval_gd') / color
        values = outcomes(path, expected=(gd_identity if planner=='gd' else evaluation_identity)(row))
        return values, path, 'passed'
    if row['id']=='D0' and planner=='cem' and color=='default':
        values, path = baseline_result(row, 'clean')
        if values is not None:
            return values, path, 'failed'
    path = DEST / row['id'] / planner / color
    return outcomes(path, expected=identity(row, planner, color)), path, 'failed'


def summarize(rows):
    cells, paired, effects = [], [], []
    for row in rows:
        for planner in ('cem','gd'):
            for color in ('default','redBlock'):
                values,path,gate = result(row,planner,color)
                n = None if values is None else sum(values.values())
                ci = (None,None) if n is None else wilson(50,n)
                cells.append(dict(id=row['id'],planner=planner,color=color,gate=gate,
                                  successes=n,episodes=50,rate=None if n is None else n/50,
                                  ci95_low=ci[0],ci95_high=ci[1],source=None if path is None else str(path)))
                if values is not None:
                    paired.extend(dict(id=row['id'],planner=planner,color=color,task=i,success=v) for i,v in values.items())
    for planner in ('cem','gd'):
        rates={(c['id'],c['color']):c['rate'] for c in cells if c['planner']==planner and c['rate'] is not None}
        for color in ('default','redBlock'):
            for appearance in ('default_only','cross_window'):
                effect=marginal_contrasts(rates,appearance,color)
                if effect is not None:effects.append(dict(planner=planner,**effect))
    payload=dict(protocol='All16 fixed epoch5, adaptive ON,50 paired tasks/color; gate failure retained, never imputed as0',
                 completed_cells=sum(c['successes'] is not None for c in cells),total_cells=64,
                 cells=cells,paired_outcomes=paired,marginal_contrasts=effects)
    save(DEST/'results.json',payload)
    for name,records in [('results.csv',cells),('paired_outcomes.csv',paired)]:
        if records:
            with (DEST/name).open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    lines=['# All16 deployment ablation','',payload['protocol'],'',
           f"Completed cells: {payload['completed_cells']}/64",'',
           '| Model | Original gate | CEM default | CEM red | GD default | GD red |',
           '|---|---|---:|---:|---:|---:|']
    for row in rows:
        sub=[c for c in cells if c['id']==row['id']]
        count=lambda c:'pending' if c['successes'] is None else f"{c['successes']}/50 ({100*c['rate']:.0f}%)"
        lines.append('| '+' | '.join([row['id'],sub[0]['gate']]+[count(c) for c in sub])+' |')
    lines += ['', 'Gate-failed models are deliberately evaluated at user request. Selected-model results are reused from the existing workers; D0 CEM default reuses its matched standalone baseline. Original selection.json is unchanged.',
              '', 'One training seed; paired50 tasks. C/D changes both color exposure and pairing. These ON-only deployments do not isolate adaptive gain. Missing cells remain pending; failures are not zero success.', '']
    (DEST/'report.md').write_text('\n'.join(lines))
    return payload


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',default='1');p.add_argument('--report-only',action='store_true')
    args=p.parse_args();DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'.worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=json.loads((OUT/'manifest.json').read_text())
        if args.report_only:summarize(rows);return
        save(DEST/'protocol.json',dict(protocol='all16-fixed-epoch5-v1',ids=[r['id'] for r in rows],
            colors=['default','redBlock'],planners=['cem','gd'],episodes=50,adaptive=True,
            gpu=args.gpu,gate_policy='evaluate rejected models; preserve original selection; reuse validated completed cells'))
        errors={}
        while True:
            for row in rows:
                s=selection(row)
                # Existing workers own gate-passing models, including future models.
                if s is None or s['selected_epoch']==5:continue
                for planner in ('cem','gd'):
                    for color in ('default','redBlock'):
                        key=f"{row['id']}/{planner}/{color}"
                        values,path,_=result(row,planner,color)
                        if values is not None or key in errors:continue
                        expected=identity(row,planner,color)
                        if sha256(Path(row['output'])/'checkpoints/model_5.pth')!=expected['checkpoint_sha256']:
                            raise RuntimeError(f'Checkpoint hash mismatch: {key}')
                        if sha256(TARGETS)!=expected['target_sha256']:raise RuntimeError('Target hash mismatch')
                        save(DEST/'status.json',dict(state='waiting_for_gpu',job=key,updated_unix=time.time(),errors=errors))
                        wait_headroom(args.gpu)
                        save(DEST/'status.json',dict(state='running',job=key,updated_unix=time.time(),errors=errors))
                        path.mkdir(parents=True,exist_ok=True)
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,WANDB_MODE='offline')
                        print('Starting',key,flush=True)
                        for attempt in range(2):
                            (path/'complete.json').unlink(missing_ok=True)
                            (path/'per_iter_logs.json').unlink(missing_ok=True)
                            rc=run_command(command(row,planner,color,path),path/'eval.log',env)
                            if rc==0 and outcomes(path,require_marker=False) is not None:
                                save(path/'complete.json',expected);break
                            if attempt==0:time.sleep(30)
                        else:errors[key]=f'evaluation failed after2 attempts; exit={rc}'
                        summarize(rows)
            summary=summarize(rows)
            done=summary['completed_cells']==64
            save(DEST/'status.json',dict(state='complete' if done else ('waiting_with_errors' if errors else 'waiting_for_remaining_models'),
                 completed_cells=summary['completed_cells'],total_cells=64,errors=errors,updated_unix=time.time()))
            if done:return
            time.sleep(60)


if __name__=='__main__':main()
