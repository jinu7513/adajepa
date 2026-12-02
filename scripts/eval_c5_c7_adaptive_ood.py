"""Priority paired C5/C7 adaptive ON/OFF in red, SNP5 and real L."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time

from scripts.factorial16 import OUT, evaluation_identity, run_command, sha256
from scripts.eval_baseline_shape_noise import command as base_command, existing as baseline_existing, target
from scripts.eval_c7_lshape import DEST as L_ROOT, identity as shape_identity
from scripts.report_factorial16 import outcomes, wilson
from scripts.adaptation_gain import save, wait_headroom

DEST=OUT/'c5_c7_adaptive_ood'
CONDITIONS=('redBlock','snp5','L')
PAUSE_MODULES=('scripts.deploy_factorial16_all','scripts.eval_c6_shape_noise')


def command(row,condition,adaptive,output):
    if condition not in CONDITIONS:raise ValueError(condition)
    cmd=base_command(row,'clean' if condition=='redBlock' else condition,output)
    cmd=[x for x in cmd if not x.startswith(('planner.adapt.steps=','planner.adapt.lr=','env_kwargs_override='))]
    return cmd+[f'planner.adapt.steps={1 if adaptive else 0}',f'planner.adapt.lr={0.0005 if adaptive else 0.0}',
                f'env_kwargs_override={"{color: Red}" if condition=="redBlock" else "null"}', 'planner.max_iter=20']


def identity(row,condition,adaptive):
    return dict(evaluation_identity(row),protocol='c5-c7-adaptive-ood-v1',id=row['id'],condition=condition,
                target_sha256=sha256(target('clean' if condition=='redBlock' else condition)),
                planner='cem',shape='L' if condition=='L' else 'T',color='Red' if condition=='redBlock' else 'default',
                seed=100,horizon=25,max_replans=20,adaptive=adaptive,adapt_steps=1 if adaptive else 0,
                adapt_lr=.0005 if adaptive else 0.,finetune_encoder=False,finetune_predictor=True,
                last_layer_only=True,corruption='snp5' if condition=='snp5' else None,
                corruption_level=.05 if condition=='snp5' else None,
                corruption_seed=20261126 if condition=='snp5' else None)


def result(row,condition,adaptive):
    path=None;expected=None
    if condition=='redBlock' and adaptive:
        path=Path(row['output'])/'eval/redBlock';expected=evaluation_identity(row)
    elif row['id']=='C7' and adaptive and condition in ('snp5','L'):
        values,path=baseline_existing(row,condition)
        if values is not None:return values,path,'reused'
    elif row['id']=='C7' and condition=='L' and not adaptive:
        path=L_ROOT/'L/off';expected=shape_identity(row,'L',False)
    if expected is not None:
        values=outcomes(path,expected=expected)
        if values is not None:return values,path,'reused'
    path=DEST/row['id']/condition/('on' if adaptive else 'off')
    return outcomes(path,expected=identity(row,condition,adaptive)),path,'priority_run'


def summarize(rows):
    records=[];comparisons=[];lookup={}
    audit=json.loads((L_ROOT/'task_audit.json').read_text())
    moving=[t['task'] for t in audit['tasks'] if t['shape']=='L' and (t['block_displacement_px']>=2 or t['block_rotation_rad']>=.02)]
    for condition in CONDITIONS:
        for row in rows:
            values={};record=dict(id=row['id'],condition=condition,episodes=50)
            for adaptive in (False,True):
                label='on' if adaptive else 'off';v,path,origin=result(row,condition,adaptive);values[adaptive]=v
                lookup[row['id'],condition,adaptive]=v
                record[label+'_successes']=None if v is None else sum(v.values())
                record[label+'_source']=str(path);record[label+'_origin']=origin
                if v is not None:
                    record[label+'_ci95']=wilson(50,sum(v.values()))
                    if condition=='L':record[label+'_moving_successes']=sum(v[i] for i in moving);record['moving_episodes']=len(moving)
            off,on=values[False],values[True]
            if off is not None and on is not None:
                record.update(gain_pp=2*(sum(on.values())-sum(off.values())),
                              on_only=sum(on[i] and not off[i] for i in on),off_only=sum(off[i] and not on[i] for i in on),
                              paired_outcomes=[dict(task=i,on=on[i],off=off[i]) for i in on])
            records.append(record)
        c5=next(x for x in records if x['id']=='C5' and x['condition']==condition)
        c7=next(x for x in records if x['id']=='C7' and x['condition']==condition)
        comparison=dict(condition=condition,inverse_adaptive_interaction_pp=None)
        if 'gain_pp' in c5 and 'gain_pp' in c7:
            comparison['inverse_adaptive_interaction_pp']=c7['gain_pp']-c5['gain_pp']
            comparison['c7_minus_c5_off_pp']=2*(c7['off_successes']-c5['off_successes'])
            comparison['c7_minus_c5_on_pp']=2*(c7['on_successes']-c5['on_successes'])
            comparison['paired_interactions']=[dict(task=i,value=int(lookup['C7',condition,True][i])-int(lookup['C7',condition,False][i])-int(lookup['C5',condition,True][i])+int(lookup['C5',condition,False][i])) for i in range(50)]
        comparisons.append(comparison)
    completed=sum(x[k] is not None for x in records for k in ('off_successes','on_successes'))
    save(DEST/'results.json',dict(completed_cells=completed,total_cells=12,cells=records,comparisons=comparisons))
    lines=['# C5 and C7 adaptive effect in red SNP5 and L','',
           'Fixed epoch5, CEM,50 paired tasks/condition,seed100,horizon25,max20 replans. C5/C7 differ by inverse loss; both use residual, SIGReg and cross-window. SNP5 uses default T; L uses default color and real L physics. Conditions are separate, not combined shifts.',
           '',f'Completed cells: {completed}/12','',
           '| Condition | Model | OFF | ON | ON minus OFF | ON only | OFF only |','|---|---|---:|---:|---:|---:|---:|']
    for c in records:
        fmt=lambda key:'pending' if c[key] is None else f"{c[key]}/50 ({2*c[key]}%)"
        lines.append('| '+' | '.join([c['condition'],c['id'],fmt('off_successes'),fmt('on_successes'),str(c.get('gain_pp','pending')),str(c.get('on_only','pending')),str(c.get('off_only','pending'))])+' |')
    lines+=['','| Condition | (C7 ON−OFF) − (C5 ON−OFF), pp |','|---|---:|']
    for c in comparisons:lines.append(f"| {c['condition']} | {c['inverse_adaptive_interaction_pp'] if c['inverse_adaptive_interaction_pp'] is not None else 'pending'} |")
    lines+=['','C7 L already has OFF36/50 and ON37/50. Matching prior cells are reused with identity validation. New OFF runs change only adaptation steps/lr; encoder remains frozen. SNP5 salt/pepper are each sampled at0.05 with replacement and seed20261126; this is not exactly5% total changed pixels. T/L goals differ; comparisons are paired within each condition. One training seed,50 tasks; descriptive differences do not establish a general interaction.','']
    (DEST/'report.md').write_text('\n'.join(lines))
    return completed


def proc_info(pid):
    try:
        raw=(Path('/proc')/str(pid)/'stat').read_text();parts=raw[raw.rfind(')')+2:].split()
        return dict(pid=int(pid),state=parts[0],start_ticks=parts[19])
    except (FileNotFoundError,ProcessLookupError):return None


def matches(record):
    current=proc_info(record['pid'])
    return current is not None and current['start_ticks']==record['start_ticks']


def resume_workers(records):
    resumed=[]
    for item in records:
        if item.get('paused_by_us') and matches(item):
            os.kill(item['pid'],signal.SIGCONT);resumed.append(item['pid'])
    save(DEST/'priority_release.json',dict(resumed_pids=resumed,updated_unix=time.time()))


def pause_workers():
    # Only pause queue parent processes. Any current plan.py child finishes normally.
    records=[];children=[]
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:args=(entry/'cmdline').read_bytes().decode().split('\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        module=next((m for m in PAUSE_MODULES if m in args),None)
        if module is None:continue
        info=proc_info(int(entry.name))
        if info is None:continue
        info.update(module=module,paused_by_us=info['state'] not in ('T','t'))
        records.append(info)
        # Persist intent before signal so a crash has a recoverable reservation record.
        save(DEST/'paused_workers.json',dict(workers=records,updated_unix=time.time()))
        if info['paused_by_us']:os.kill(info['pid'],signal.SIGSTOP)
        try:child_ids=(entry/'task'/entry.name/'children').read_text().split()
        except FileNotFoundError:child_ids=[]
        for pid in child_ids:
            child=proc_info(pid)
            if child:children.append(child)
    return records,children


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',default='1');p.add_argument('--report-only',action='store_true');p.add_argument('--release-priority',action='store_true');args=p.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'.worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=json.loads((OUT/'manifest.json').read_text());rows=[next(r for r in rows if r['id']==id) for id in ('C5','C7')]
        if args.release_priority:
            f=DEST/'paused_workers.json'
            if f.exists():resume_workers(json.loads(f.read_text())['workers'])
            return
        if args.report_only:summarize(rows);return
        # A previous interrupted run must not strand its paused queues.
        prior=DEST/'paused_workers.json'
        if prior.exists():resume_workers(json.loads(prior.read_text())['workers'])
        protocol=dict(description='User-prioritized C5/C7 adaptive comparison',gpu=args.gpu,jobs=[identity(row,c,a) for c in CONDITIONS for row in rows for a in (False,True)])
        save(DEST/'protocol.json',protocol)
        for row in rows:
            assert sha256(Path(row['output'])/'checkpoints/model_5.pth')==evaluation_identity(row)['checkpoint_sha256']
        audit=json.loads((L_ROOT/'task_audit.json').read_text())
        assert sha256(target('clean'))==audit['source_sha256']
        assert sha256(target('L'))==audit['l_target_sha256']
        summarize(rows)
        paused=[]
        def terminate(signum,frame):raise RuntimeError(f'Priority worker interrupted by signal{signum}')
        signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGINT,terminate)
        try:
            paused,children=pause_workers()
            while any(matches(c) and proc_info(c['pid'])['state'] not in ('Z','X') for c in children):
                save(DEST/'status.json',dict(state='waiting_for_current_evaluation_to_finish',active_child_pids=[c['pid'] for c in children if matches(c) and proc_info(c['pid'])['state'] not in ('Z','X')],updated_unix=time.time()))
                time.sleep(15)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
            for condition in CONDITIONS:
                # Prioritize the user's C7 comparison, then fill the matched C5 pair.
                for id in ('C7','C5'):
                    row=next(r for r in rows if r['id']==id)
                    for adaptive in (True,False):
                        values,path,origin=result(row,condition,adaptive)
                        if values is not None:continue
                        job=f"{id}/{condition}/{'on' if adaptive else 'off'}"
                        save(DEST/'status.json',dict(state='waiting_for_gpu',job=job,updated_unix=time.time()))
                        wait_headroom(args.gpu)
                        path.mkdir(parents=True,exist_ok=True)
                        save(DEST/'status.json',dict(state='running',job=job,updated_unix=time.time()))
                        print('Starting',job,flush=True)
                        for attempt in range(2):
                            (path/'complete.json').unlink(missing_ok=True);(path/'per_iter_logs.json').unlink(missing_ok=True)
                            rc=run_command(command(row,condition,adaptive,path),path/'eval.log',env)
                            if rc==0 and outcomes(path,require_marker=False) is not None:
                                save(path/'complete.json',identity(row,condition,adaptive));break
                            if attempt==0:time.sleep(30)
                        else:raise RuntimeError(f'Failed after2 attempts: {job}')
                        summarize(rows)
            assert summarize(rows)==12
            save(DEST/'status.json',dict(state='running_c4567_default_red_extension',ood_completed_cells=12,updated_unix=time.time()))
            from scripts.eval_c4567_adaptive_cem import run as run_extension
            run_extension(args.gpu)
            save(DEST/'status.json',dict(state='complete',ood_completed_cells=12,c4567_completed_cells=16,updated_unix=time.time()))
        except BaseException as error:
            save(DEST/'status.json',dict(state='failed',error=str(error),updated_unix=time.time()));raise
        finally:
            # Recover persisted records too if an exception occurred during acquisition.
            f=DEST/'paused_workers.json'
            if f.exists():resume_workers(json.loads(f.read_text())['workers'])

if __name__=='__main__':main()
