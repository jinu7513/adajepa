"""Matched default/red CEM adaptation gains for C4-C7; called by priority worker."""
import argparse
import json
import os
from pathlib import Path
import time
from scripts.factorial16 import OUT,evaluation_identity,sha256,run_command
from scripts.adaptation_gain import save,wait_headroom
from scripts.eval_baseline_shape_noise import command as base_command
from scripts.eval_c7_lshape import DEST as L_ROOT,identity as shape_identity
from scripts.report_factorial16 import outcomes

DEST=OUT/'c4567_adaptive_cem'
IDS=('C4','C5','C6','C7')


def command(row,color,output):
    cmd=base_command(row,'clean',output)
    cmd=[x for x in cmd if not x.startswith(('planner.adapt.steps=','planner.adapt.lr=','env_kwargs_override='))]
    return cmd+['planner.adapt.steps=0','planner.adapt.lr=0', 'planner.max_iter=20',
                f'env_kwargs_override={"{color: Red}" if color=="redBlock" else "null"}']


def identity(row,color):
    return dict(evaluation_identity(row),protocol='c4567-cem-adaptive-v1',id=row['id'],color=color,
                planner='cem',seed=100,adaptive=False,adapt_steps=0,adapt_lr=0.,horizon=25,max_replans=20)


def result(row,color,adaptive):
    if adaptive:
        p=Path(row['output'])/'eval'/color
        return outcomes(p,expected=evaluation_identity(row)),p
    if row['id']=='C7' and color=='default':
        p=L_ROOT/'T/off';v=outcomes(p,expected=shape_identity(row,'T',False))
        if v is not None:return v,p
    if row['id'] in ('C5','C7') and color=='redBlock':
        from scripts.eval_c5_c7_adaptive_ood import result as ood_result
        v,p,_=ood_result(row,'redBlock',False)
        if v is not None:return v,p
    p=DEST/row['id']/color/'off'
    return outcomes(p,expected=identity(row,color)),p


def summarize(rows):
    cells=[];contrasts=[]
    for color in ('default','redBlock'):
        gains={}
        for row in rows:
            on,on_path=result(row,color,True);off,off_path=result(row,color,False)
            c=dict(id=row['id'],color=color,episodes=50,on_successes=None if on is None else sum(on.values()),
                   off_successes=None if off is None else sum(off.values()),on_path=str(on_path),off_path=str(off_path))
            if on is not None and off is not None:
                gains[row['id']]=2*(sum(on.values())-sum(off.values()))
                c.update(gain_pp=gains[row['id']],on_only=sum(on[i] and not off[i] for i in on),off_only=sum(off[i] and not on[i] for i in on),
                         paired_outcomes=[dict(task=i,on=on[i],off=off[i]) for i in on])
            cells.append(c)
        contrasts.append(dict(color=color,
            residual_gain_without_inverse_pp=gains['C5']-gains['C4'] if {'C5','C4'}<=gains.keys() else None,
            residual_gain_with_inverse_pp=gains['C7']-gains['C6'] if {'C7','C6'}<=gains.keys() else None,
            inverse_gain_without_residual_pp=gains['C6']-gains['C4'] if {'C6','C4'}<=gains.keys() else None,
            inverse_gain_with_residual_pp=gains['C7']-gains['C5'] if {'C7','C5'}<=gains.keys() else None,
            residual_inverse_adaptation_interaction_pp=gains['C7']-gains['C5']-gains['C6']+gains['C4'] if len(gains)==4 else None))
    completed=sum(c[k] is not None for c in cells for k in ('on_successes','off_successes'))
    save(DEST/'results.json',dict(completed_cells=completed,total_cells=16,cells=cells,contrasts=contrasts))
    lines=['# C4 C5 C6 C7 CEM adaptive ON OFF','',
           'Fixed epoch5,50 paired tasks/color,seed100,horizon25,max20 replans; default/red separately. All use cross-window and SIGReg. C4/C6 direct,C5/C7 residual; C6/C7 inverse. OFF steps0/lr0; other evaluation settings unchanged.',
           '',f'Completed cells: {completed}/16','', '| Model | Color | OFF | ON | Gain pp |','|---|---|---:|---:|---:|']
    for c in cells:
        fmt=lambda key:'pending' if c[key] is None else f"{c[key]}/50 ({2*c[key]}%)"
        lines.append(f"| {c['id']} | {c['color']} | {fmt('off_successes')} | {fmt('on_successes')} | {c.get('gain_pp','pending')} |")
    lines+=['','Gain contrasts and paired outcomes are in results.json. One training seed; no missing cell is scored as0. Existing validated ON,C7 default OFF,and priority red OFF are reused.','']
    (DEST/'report.md').write_text('\n'.join(lines));return completed


def run(gpu='1'):
    DEST.mkdir(parents=True,exist_ok=True)
    rows=json.loads((OUT/'manifest.json').read_text());rows=[next(r for r in rows if r['id']==id) for id in IDS]
    save(DEST/'protocol.json',dict(description='User requested C4-C7 default/red CEM ON/OFF',jobs=[identity(r,c) for r in rows for c in ('default','redBlock')]))
    summarize(rows)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    # C5 default fills the residual pair first; then the two direct models.
    for id in ('C5','C4','C6','C7'):
        row=next(r for r in rows if r['id']==id)
        if sha256(Path(row['output'])/'checkpoints/model_5.pth')!=evaluation_identity(row)['checkpoint_sha256']:raise RuntimeError('Changed checkpoint')
        for color in ('default','redBlock'):
            values,path=result(row,color,False)
            if values is not None:continue
            save(DEST/'status.json',dict(state='waiting_for_gpu',id=id,color=color,updated_unix=time.time()))
            wait_headroom(gpu);path.mkdir(parents=True,exist_ok=True)
            save(DEST/'status.json',dict(state='running',id=id,color=color,updated_unix=time.time()))
            print('Starting CEM OFF',id,color,flush=True)
            for attempt in range(2):
                (path/'complete.json').unlink(missing_ok=True);(path/'per_iter_logs.json').unlink(missing_ok=True)
                rc=run_command(command(row,color,path),path/'eval.log',env)
                if rc==0 and outcomes(path,require_marker=False) is not None:save(path/'complete.json',identity(row,color));break
                if attempt==0:time.sleep(30)
            else:raise RuntimeError(f'CEM OFF failed: {id}/{color}')
            summarize(rows)
    assert summarize(rows)==16
    save(DEST/'status.json',dict(state='complete',updated_unix=time.time()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--report-only',action='store_true');a=p.parse_args()
    if not a.report_only:p.error('Run through scripts.eval_c5_c7_adaptive_ood to preserve priority reservation')
    DEST.mkdir(parents=True,exist_ok=True)
    rows=json.loads((OUT/'manifest.json').read_text());summarize([r for r in rows if r['id'] in IDS])
