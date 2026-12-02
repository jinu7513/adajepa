"""User-authorized fixed-epoch D0/C0 baselines, including gate-rejected D0.

Original selection metadata and the main factorial eligibility policy are untouched.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time

from scripts.factorial16 import OUT, ROOT, TARGETS, evaluation_identity, run_command, sha256
from scripts.report_factorial16 import outcomes, wilson
from scripts.eval_c7_lshape import DEST as SHAPE_ROOT, identity as shape_identity
from scripts.adaptation_gain import save, wait_headroom

DEST=OUT/'baseline_shape_noise'
CONDITIONS=('clean','snp1','snp5','L')


def target(condition):
    if condition not in CONDITIONS:raise ValueError(condition)
    return SHAPE_ROOT/'L_segments.pkl' if condition=='L' else TARGETS


def command(row,condition,output):
    """Explicit epoch5, no representation-gate mutation or hidden selection override."""
    cmd=[sys.executable,'plan.py','--config-name','adajepa_plan_cem_pushobj',
         f"ckpt_base_path={row['output']}",'model_epoch=5','goal_source=segments',
         f'eval_data_path={target(condition)}',f"seed={row['evaluation_seed']}",
         f"n_evals={row['evaluation_episodes_per_color']}",
         'planner.adapt.finetune_encoder=false','planner.adapt.finetune_predictor=true',
         'planner.adapt.last_layer_only=true','planner.adapt.lr=0.0005','planner.adapt.steps=1',
         '+planner.adapt.probe_feedback=true','+planner.adapt.pair_episode_rng=true',
         '+planner.save_replan_video=false','env_kwargs_override=null',
         '+wandb_logging=false',f'hydra.run.dir={output}']
    if condition in ('snp1','snp5'):
        cmd += [f'ood_corruption={condition}',f"ood_level={.01 if condition=='snp1' else .05}",'+corruption_seed=20261126']
    return cmd


def identity(row,condition):
    selection=json.loads((Path(row['output'])/'selection.json').read_text())
    return dict(protocol='fixed-epoch5-baseline-shape-noise-v1',id=row['id'],epoch=5,
                checkpoint_sha256=selection['checkpoint_metrics']['5']['sha256'],
                target_sha256=sha256(target(condition)),episodes=50,seed=100,
                condition=condition,shape='L' if condition=='L' else 'T',
                corruption=condition if condition.startswith('snp') else None,
                corruption_seed=20261126 if condition.startswith('snp') else None,
                corruption_level={ 'snp1':.01,'snp5':.05 }.get(condition),
                planner='cem',adaptive=True,adapt_steps=1,adapt_lr=.0005,
                max_replans=20,horizon=25,finetune_encoder=False,
                original_selection_passed=selection['selected_epoch']==5,
                gate_exception='user-requested fixed epoch5 baseline evaluation; original selection unchanged')


def existing(row,condition):
    """Reuse only validated C0 clean and C7 reference evaluations."""
    run=Path(row['output'])
    if row['id']=='C0' and condition=='clean':
        path=run/'eval/default';expected=evaluation_identity(row)
    elif row['id']=='C7':
        expected=evaluation_identity(row)
        if condition=='clean':path=run/'eval/default'
        elif condition=='L':
            path=SHAPE_ROOT/'L/on';expected=shape_identity(row,'L',True)
        else:
            path=run/'eval_ood'/condition
            expected=dict(expected,corruption=condition,level=.01 if condition=='snp1' else .05,
                          corruption_seed=20261126,planner='cem',max_replans=20,base_color='default')
    else:return None,None
    return outcomes(path,expected=expected),path


def result(row,condition):
    values,path=existing(row,condition)
    if values is not None:return values,path
    path=DEST/row['id']/condition
    return outcomes(path,expected=identity(row,condition)),path


def summarize(rows):
    audit=json.loads((SHAPE_ROOT/'task_audit.json').read_text())
    cells=[];comparisons=[]
    for row in rows:
        clean,_=result(row,'clean')
        for condition in CONDITIONS:
            values,path=result(row,condition)
            shape='L' if condition=='L' else 'T'
            moving=[t['task'] for t in audit['tasks'] if t['shape']==shape and (t['block_displacement_px']>=2 or t['block_rotation_rad']>=.02)]
            cell=dict(id=row['id'],condition=condition,episodes=50,path=str(path),
                      successes=None if values is None else sum(values.values()),moving_tasks=len(moving),
                      moving_successes=None if values is None else sum(values[i] for i in moving),
                      selection_passed=json.loads((Path(row['output'])/'selection.json').read_text())['selected_epoch']==5)
            if values is not None:
                cell['ci95']=wilson(50,sum(values.values()))
                if clean is not None and condition in ('snp1','snp5'):
                    cell['shift_minus_clean_pp']=2*(sum(values.values())-sum(clean.values()))
            cells.append(cell)
            c7=next(r for r in rows if r['id']=='C7')
            reference,_=existing(c7,condition)
            if row['id']!='C7' and values is not None and reference is not None:
                comparisons.append(dict(id=row['id'],condition=condition,c7_minus_baseline_pp=2*(sum(reference.values())-sum(values.values())),
                                        c7_only=sum(reference[i] and not values[i] for i in values),
                                        baseline_only=sum(values[i] and not reference[i] for i in values),
                                        outcomes=[dict(task=i,baseline=values[i],c7=reference[i]) for i in values]))
    save(DEST/'results.json',dict(cells=cells,paired_vs_c7=comparisons))
    lines=['# D0 / C0 / C7 baseline robustness comparison','',
           'Fixed epoch5, CEM, adaptive ON, default object color,50 paired tasks,seed100,horizon25,max20 replans. D0 is evaluated at the user request despite failing the original effective-rank gate; its original selection record is unchanged. C0 clean and C7 results are reused only with matching completion identities.',
           '', '| Model | Original gate | Clean T | SNP1 | SNP5 | Real L |','|---|---|---:|---:|---:|---:|']
    for row in rows:
        entries=[next(c for c in cells if c['id']==row['id'] and c['condition']==cond) for cond in CONDITIONS]
        counts=['pending' if c['successes'] is None else f"{c['successes']}/50 ({2*c['successes']}%)" for c in entries]
        lines.append(f"| {row['id']} | {'passed' if entries[0]['selection_passed'] else 'FAILED — evaluated as requested baseline'} | "+' | '.join(counts)+' |')
    lines+=['','## Moving-object subset in L','', '| Model | Success |','|---|---:|']
    for c in cells:
        if c['condition']=='L':lines.append(f"| {c['id']} | {'pending' if c['moving_successes'] is None else str(c['moving_successes'])+'/'+str(c['moving_tasks'])} |")
    lines+=['','SNP labels are per-salt/per-pepper sampling settings, not exact total changed-pixel fractions. Corrupted initial, goal and feedback images use the same existing C7 seed policy. L uses the exact C7 L target file; T/L goals are generated in their respective physics and have different difficulty. Do not interpret clean-to-L change as a pure visual robustness effect. One training seed; intervals are episode-sampling uncertainty only. No claims about adaptive contribution without OFF controls.', '']
    (DEST/'report.md').write_text('\n'.join(lines))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',type=int,default=1);parser.add_argument('--report-only',action='store_true')
    args=parser.parse_args();DEST.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((OUT/'manifest.json').read_text())
    rows=[next(r for r in manifest if r['id']==id) for id in ('D0','C0','C7')]
    if args.report_only:summarize(rows);return
    lock=(DEST/'.worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    audit=json.loads((SHAPE_ROOT/'task_audit.json').read_text())
    assert sha256(TARGETS)==audit['source_sha256']
    assert sha256(target('L'))==audit['l_target_sha256']
    protocol=dict(description='User explicitly requested baseline D0 regardless of eligibility, plus C0 SNP/L comparison. Fixed epoch5; adaptive ON only.',
                  jobs=[identity(row,c) for row in rows[:2] for c in CONDITIONS],
                  original_selection_sha256={row['id']:sha256(Path(row['output'])/'selection.json') for row in rows},
                  source_target_sha256=audit['source_sha256'],l_target_sha256=audit['l_target_sha256'])
    if (DEST/'protocol.json').exists() and json.loads((DEST/'protocol.json').read_text())!=protocol:
        raise RuntimeError('Immutable baseline protocol changed')
    save(DEST/'protocol.json',protocol);summarize(rows)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.gpu),WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',
             OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    for row in rows[:2]:
        if sha256(Path(row['output'])/'checkpoints/model_5.pth')!=identity(row,'clean')['checkpoint_sha256']:
            raise RuntimeError('Checkpoint hash mismatch')
        for condition in CONDITIONS:
            values,_=result(row,condition)
            if values is not None:continue
            save(DEST/'status.json',dict(state='waiting_for_gpu_headroom',id=row['id'],condition=condition,updated_unix=time.time()))
            wait_headroom(args.gpu)
            path=DEST/row['id']/condition;path.mkdir(parents=True,exist_ok=True)
            expected=identity(row,condition)
            (path/'complete.json').unlink(missing_ok=True);(path/'per_iter_logs.json').unlink(missing_ok=True)
            save(DEST/'status.json',dict(state='running',id=row['id'],condition=condition,updated_unix=time.time()))
            print(f"Starting {row['id']} {condition} fixed epoch5 CEM adaptive ON",flush=True)
            rc=run_command(command(row,condition,path),path/'eval.log',env)
            if rc or outcomes(path,require_marker=False) is None:raise RuntimeError(f'Incomplete evaluation: {path}')
            if sha256(Path(row['output'])/'selection.json')!=protocol['original_selection_sha256'][row['id']]:
                raise RuntimeError('Original selection metadata changed')
            save(path/'complete.json',expected);summarize(rows)
    save(DEST/'status.json',dict(state='complete',updated_unix=time.time()))


if __name__=='__main__':
    try:main()
    except Exception as e:
        if not isinstance(e,BlockingIOError):save(DEST/'status.json',dict(state='failed',error=str(e),updated_unix=time.time()))
        raise
