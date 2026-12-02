"""S0/S7: matched multicolor training with same input/target color per window."""
import argparse
import copy
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from scripts.factorial16 import OUT, DATA, SOURCE, TARGETS, sha256, train_command, run_command
from scripts.adaptation_gain import save
from scripts.deploy_factorial16_all import command as deployment_command, identity as deployment_identity, result as original_result
from scripts.report_factorial16 import outcomes, wilson

DEST=OUT/'same_window_controls'


def make_rows(original,root=DEST):
    rows=[]
    for n in (0,7):
        row=copy.deepcopy(next(r for r in original if r['id']==f'C{n}'))
        row.update(id=f'S{n}',appearance='same_window_random',epochs=5,checkpoint_epochs=[3,5],
                   output=str(root/f'S{n}'))
        rows.append(row)
    return rows


def register():
    DEST.mkdir(parents=True,exist_ok=True)
    rows=make_rows(json.loads((OUT/'manifest.json').read_text()))
    protocol=dict(training_epochs=5,checkpoint_epochs=[3,5],deployment_epoch=5,requested_on='2026-11-30',
                  reason='Same-window multicolor controls for models0 and7; all fixed-epoch checkpoints deployed regardless of gate')
    for name,payload in [('manifest.json',rows),('execution_protocol.json',protocol)]:
        p=DEST/name
        if p.exists() and json.loads(p.read_text())!=payload:raise RuntimeError(f'Immutable protocol differs: {p}')
        if not p.exists():save(p,payload)
    return rows


def identity(row,planner,color):
    return dict(deployment_identity(row,planner,color),protocol='same-window-control-deployment-v1')


def summarize():
    with (DEST/'.report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        originals=json.loads((OUT/'manifest.json').read_text())
        controls=json.loads((DEST/'manifest.json').read_text())
        cells=[]
        for name in ('D0','S0','C0','D7','S7','C7'):
            row=next(r for r in originals+controls if r['id']==name)
            s=Path(row['output'])/'selection.json'
            selection=json.loads(s.read_text()) if s.exists() else None
            for planner in ('cem','gd'):
                for color in ('default','redBlock'):
                    if name.startswith('S'):
                        path=Path(row['output'])/'deployment'/planner/color
                        values=outcomes(path,expected=identity(row,planner,color)) if selection else None
                    else:values,path,_=original_result(row,planner,color)
                    count=None if values is None else sum(values.values())
                    cell=dict(id=name,planner=planner,color=color,successes=count,episodes=50,
                              gate='pending' if selection is None else ('passed' if selection['selected_epoch']==5 else 'failed'),
                              source=str(path) if path else None)
                    if values is not None:cell.update(ci95=wilson(50,count),outcomes=values)
                    cells.append(cell)
        save(DEST/'results.json',dict(cells=cells))
        lines=['# Same window color controls S0 and S7','',
               'D: default only. S: random training color per window, input and target same. C: random different input and target colors. Colors default/blue/green; red held out. Training seed0, common initialization,5 epochs. Deploy epoch5 regardless of gate, adaptive ON,50 paired tasks/color,seed100,horizon25,max20 replans.',
               '', '| Model | Gate | CEM default | CEM red | GD default | GD red |','|---|---|---:|---:|---:|---:|']
        for name in ('D0','S0','C0','D7','S7','C7'):
            sub=[c for c in cells if c['id']==name]
            lines.append('| '+' | '.join([name,sub[0]['gate']]+['pending' if c['successes'] is None else f"{c['successes']}/50 ({2*c['successes']}%)" for c in sub])+' |')
        lines+=['','Compare S-D for multicolor exposure and C-S for different-color pairing at matched training-color support. Per-window color schedules are seeded but not exactly identical across S/C; one training seed cannot establish generality. No new color loss or latent split is introduced. SNP/L are separate studies, not included in this run.','']
        (DEST/'report.md').write_text('\n'.join(lines))


def status(row,state,**kwargs):
    save(Path(row['output'])/'status.json',dict(state=state,id=row['id'],updated_unix=time.time(),**kwargs))


def checked(cmd,log,env):
    rc=run_command(cmd,log,env)
    if rc:raise RuntimeError(f'Command failed rc={rc}: {cmd[:4]} ; log={log}')


def worker(row,gpu):
    run=Path(row['output']);run.mkdir(parents=True,exist_ok=True)
    with (run/'.worker.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Hold the same reservation as the existing training workers, without preemption.
        with (OUT/f'.worker-gpu{gpu}.lock').open('a') as gpu_lock:
            while True:
                try:fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:
                    status(row,'waiting_for_existing_training_worker',gpu=gpu);time.sleep(30)
            while True:
                used=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
                if used<1000:break
                status(row,'waiting_for_gpu_headroom',gpu=gpu,memory_used_mib=used);time.sleep(30)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),DATASET_DIR=str(DATA.parent),WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
            if sha256(SOURCE)!=row['initialization_sha256'] or sha256(TARGETS)!=row['evaluation_targets_sha256']:
                raise RuntimeError('Source checkpoint or evaluation targets changed')
            if not all((run/f'checkpoints/model_{ep}.pth').exists() for ep in [3,5]):
                if shutil.disk_usage(DEST).free<8*1024**3:raise RuntimeError('Need8GiB free space')
                status(row,'training',gpu=gpu)
                checked(train_command(row),run/'train.log',env)
                if not all((run/f'checkpoints/model_{ep}.pth').exists() for ep in [3,5]):raise RuntimeError('Missing completed checkpoint')
            if not (run/'selection.json').exists():
                status(row,'selection_diagnostic',gpu=gpu)
                checked([sys.executable,'-m','scripts.select_factorial16',str(run)],run/'selection.log',env)
            for planner in ('cem','gd'):
                for color in ('default','redBlock'):
                    path=run/'deployment'/planner/color;expected=identity(row,planner,color)
                    if outcomes(path,expected=expected) is not None:continue
                    if sha256(run/'checkpoints/model_5.pth')!=expected['checkpoint_sha256']:raise RuntimeError('Checkpoint hash changed')
                    path.mkdir(parents=True,exist_ok=True)
                    status(row,'deployment',gpu=gpu,planner=planner,color=color)
                    for attempt in range(2):
                        (path/'complete.json').unlink(missing_ok=True);(path/'per_iter_logs.json').unlink(missing_ok=True)
                        rc=run_command(deployment_command(row,planner,color,path),path/'eval.log',env)
                        if rc==0 and outcomes(path,require_marker=False) is not None:
                            save(path/'complete.json',expected);break
                        if attempt==0:time.sleep(30)
                    else:raise RuntimeError(f'Deployment failed: {planner}/{color}')
                    summarize()
            selection=json.loads((run/'selection.json').read_text())
            if selection['selected_epoch']==5 and not (run/'probes.json').exists():
                status(row,'probe',gpu=gpu)
                checked([sys.executable,'-m','scripts.probe_factorial16',str(run)],run/'probe.log',env)
            status(row,'complete',gpu=gpu,probe='completed' if (run/'probes.json').exists() else 'skipped_gate_rejected')
            summarize()


def main():
    p=argparse.ArgumentParser();p.add_argument('--init',action='store_true');p.add_argument('--id',choices=['S0','S7']);p.add_argument('--gpu',type=int,choices=[0,2]);args=p.parse_args()
    rows=register()
    if args.init:summarize();return
    if args.id is None or args.gpu is None:p.error('--id and --gpu required')
    row=next(r for r in rows if r['id']==args.id)
    try:worker(row,args.gpu)
    except Exception as error:
        if not isinstance(error,BlockingIOError):status(row,'failed',error=str(error),gpu=args.gpu)
        raise

if __name__=='__main__':main()
