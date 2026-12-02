"""C7 zero-shot real L-object evaluation, paired adaptive ON/OFF, no retraining."""
import argparse
import fcntl
import json
import os
import pickle
import random
import time
from pathlib import Path

import numpy as np
from scripts.factorial16 import OUT, TARGETS, eval_command, evaluation_identity, run_command, sha256
from scripts.report_factorial16 import outcomes, wilson
from scripts.adaptation_gain import save, wait_headroom

DEST = OUT/'C7'/'shape_L_study'


def prepare():
    from env.pusht.pusht_wrapper import PushTWrapper
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    DEST.mkdir(parents=True,exist_ok=True)
    target=DEST/'L_segments.pkl'
    with TARGETS.open('rb') as f:
        source=pickle.load(f)
    data=dict(source,shape='L',segments=[dict(s,shape='L') for s in source['segments']])
    blob=pickle.dumps(data,protocol=4)
    if target.exists() and target.read_bytes()!=blob:
        raise RuntimeError('Existing L targets differ')
    if not target.exists():
        target.write_bytes(blob)
    chosen=random.Random(100).sample(list(enumerate(source['segments'])),50)
    records=[]; previews=[]
    for shape in ('T','L'):
        env=PushTWrapper(with_velocity=True)
        env.update_env({'shape':shape})
        for i,(source_index,segment) in enumerate(chosen):
            state=np.asarray(segment['states'][0],dtype=np.float32)
            if len(state)==5:
                state=np.r_[state,np.zeros(2,dtype=np.float32)]
            obs,states=env.rollout(100*i+1,state,np.asarray(segment['actions'],dtype=np.float32)/100.)
            start,goal=states[0],states[-1]
            if not np.isfinite(states).all():
                raise RuntimeError('Nonfinite replay')
            before=env.eval_state(goal,start)['success']
            angle=float(abs(np.arctan2(np.sin(goal[4]-start[4]),np.cos(goal[4]-start[4]))))
            records.append(dict(shape=shape,task=i,source_index=source_index,episode=int(segment['ep_idx']),
                                offset=int(segment['offset']),initial_state=start.tolist(),goal_state=goal.tolist(),
                                initial_success=bool(before),block_displacement_px=float(np.linalg.norm(goal[2:4]-start[2:4])),
                                block_rotation_rad=angle))
            # Verify resetting to the reachable goal preserves its coordinates.
            _,actual=env.prepare(100*i+1,goal)
            if not env.eval_state(goal,actual)['success']:
                raise RuntimeError('Goal reset is not self-consistent')
            if i<3:
                previews.append((shape,i,obs['visual'][0],obs['visual'][-1]))
        env.close()
    save(DEST/'task_audit.json',dict(source_sha256=sha256(TARGETS),l_target_sha256=sha256(target),
                                  protocol='Same sampled source indices, initial states, actions and seeds; goals replayed separately in real T/L physics. Goals are reachable but different, so T/L task difficulty is not identical. No outcome-based filtering.',
                                  tasks=records))
    fig,axes=plt.subplots(6,2,figsize=(7,18))
    for ax,(shape,i,start,goal) in zip(axes,previews):
        for a,im,label in zip(ax,(start,goal),('initial','reachable goal')):
            a.imshow(im);a.set_title(f'{shape}, task {i}: {label}');a.axis('off')
    fig.tight_layout();fig.savefig(DEST/'task_preview.png',dpi=120);plt.close(fig)
    return target


def command(row,shape,adaptive,output):
    cmd=eval_command(row,'default')
    cmd=[s for s in cmd if not s.startswith(('eval_data_path=','hydra.run.dir='))]
    target=TARGETS if shape=='T' else DEST/'L_segments.pkl'
    return cmd+[f'eval_data_path={target}',f'hydra.run.dir={output}',
                f'planner.adapt.steps={1 if adaptive else 0}',f'planner.adapt.lr={0.0005 if adaptive else 0.0}']


def identity(row,shape,adaptive):
    return dict(evaluation_identity(row),shape=shape,adaptive=adaptive,planner='cem',
                target_sha256=sha256(TARGETS if shape=='T' else DEST/'L_segments.pkl'),
                protocol='real-L-v1',seed=100,horizon=25,max_replans=20,
                finetune_encoder=False,finetune_predictor=True,adapt_steps=1 if adaptive else 0)


def summarize(row):
    audit=json.loads((DEST/'task_audit.json').read_text())
    records=[]; paired=[]
    for shape in ('T','L'):
        results={}
        for adaptive in (False,True):
            if shape=='T' and adaptive:
                values=outcomes(Path(row['output'])/'eval/default',expected=evaluation_identity(row))
            else:
                values=outcomes(DEST/shape/('on' if adaptive else 'off'),expected=identity(row,shape,adaptive))
            results[adaptive]=values
            tasks=[t for t in audit['tasks'] if t['shape']==shape]
            moving=[t['task'] for t in tasks if t['block_displacement_px']>=2 or t['block_rotation_rad']>=.02]
            record=dict(shape=shape,adaptive=adaptive,episodes=50,successes=None if values is None else sum(values.values()),
                        initial_successes=sum(t['initial_success'] for t in tasks),moving_tasks=len(moving),
                        moving_successes=None if values is None else sum(values[i] for i in moving))
            if values is not None:
                record['ci95']=wilson(50,record['successes'])
            records.append(record)
        off,on=results[False],results[True]
        if off is not None and on is not None:
            paired.append(dict(shape=shape,gain_pp=2*(sum(on.values())-sum(off.values())),
                               on_only=sum(on[i] and not off[i] for i in on),off_only=sum(off[i] and not on[i] for i in on),
                               tasks=[dict(task=i,on=on[i],off=off[i]) for i in on]))
    save(DEST/'results.json',dict(checkpoint_sha256=evaluation_identity(row)['checkpoint_sha256'],rows=records,paired=paired))
    lines=['# C7 real L-shape transfer','',audit['protocol'],'',
           'Default color, no retraining. CEM, 50 tasks, seed100, horizon25, maximum20 replans. Existing T adaptive ON reused. Changing real shape also changes contact geometry/inertia; this is not proof of contour reliance.',
           '', '| Shape | Adaptive | Success | Moving-subset success | Initially successful tasks |', '|---|---|---:|---:|---:|']
    for r in records:
        count='pending' if r['successes'] is None else f"{r['successes']}/50 ({2*r['successes']}%)"
        moving='pending' if r['moving_successes'] is None else f"{r['moving_successes']}/{r['moving_tasks']}"
        lines.append(f"| {r['shape']} | {'ON' if r['adaptive'] else 'OFF'} | {count} | {moving} | {r['initial_successes']} |")
    for r in paired:
        lines.append(f"\n{r['shape']} adaptive gain: {r['gain_pp']:+} pp; ON-only {r['on_only']}, OFF-only {r['off_only']}.")
    (DEST/'report.md').write_text('\n'.join(lines)+'\n')


def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--gpu',type=int,default=1)
    args=p.parse_args();DEST.mkdir(parents=True,exist_ok=True)
    lock=(DEST/'.worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    row=next(r for r in json.loads((OUT/'manifest.json').read_text()) if r['id']=='C7')
    if not (DEST/'task_audit.json').exists():prepare()
    expected=evaluation_identity(row)
    assert sha256(Path(row['output'])/'checkpoints'/f"model_{expected['epoch']}.pth")==expected['checkpoint_sha256']
    audit=json.loads((DEST/'task_audit.json').read_text())
    assert sha256(TARGETS)==audit['source_sha256']==expected['target_sha256']
    assert sha256(DEST/'L_segments.pkl')==audit['l_target_sha256']
    summarize(row)
    if args.prepare_only:return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.gpu),WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',
             OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    for shape,adaptive in [('L',False),('L',True),('T',False)]:
        output=DEST/shape/('on' if adaptive else 'off');expected=identity(row,shape,adaptive)
        if outcomes(output,expected=expected) is not None:continue
        # Check headroom before launch; this is shared GPU use, not an exclusive lock.
        wait_headroom(args.gpu)
        output.mkdir(parents=True,exist_ok=True)
        (output/'complete.json').unlink(missing_ok=True);(output/'per_iter_logs.json').unlink(missing_ok=True)
        save(DEST/'status.json',dict(state='running',shape=shape,adaptive=adaptive,updated_unix=time.time()))
        print(f'Starting {shape} adaptive={adaptive}',flush=True)
        rc=run_command(command(row,shape,adaptive,output),output/'eval.log',env)
        if rc or outcomes(output,require_marker=False) is None:raise RuntimeError(f'Evaluation failed: {output}')
        save(output/'complete.json',expected);summarize(row)
    save(DEST/'status.json',dict(state='complete',updated_unix=time.time()))


if __name__=='__main__':
    try:main()
    except Exception as e:
        if not isinstance(e,BlockingIOError):save(DEST/'status.json',dict(state='failed',error=str(e),updated_unix=time.time()))
        raise
