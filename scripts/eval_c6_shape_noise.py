"""Matched C6 salt-and-pepper and real-L evaluations, after all16 fill-in jobs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
from scripts.factorial16 import OUT, TARGETS, evaluation_identity, run_command, sha256
from scripts.eval_baseline_shape_noise import command, identity as baseline_identity, result as baseline_result, target, SHAPE_ROOT
from scripts.report_factorial16 import outcomes, wilson
from scripts.adaptation_gain import save, wait_headroom

DEST=OUT/'C6/shape_noise_study'
CONDITIONS=('snp1','snp5','L')


def identity(row,condition):
    result=baseline_identity(row,condition)
    result.update(protocol='c6-shape-noise-v1',gate_exception=None)
    return result


def summarize(rows):
    row=next(r for r in rows if r['id']=='C6')
    audit=json.loads((SHAPE_ROOT/'task_audit.json').read_text())
    moving=[t['task'] for t in audit['tasks'] if t['shape']=='L' and (t['block_displacement_px']>=2 or t['block_rotation_rad']>=.02)]
    cells=[];paired=[]
    for model in ('D0','C0','C6','C7'):
        r=next(r for r in rows if r['id']==model)
        for cond in ('clean',*CONDITIONS):
            if model=='C6':
                path=Path(row['output'])/'eval/default' if cond=='clean' else DEST/cond
                expected=evaluation_identity(row) if cond=='clean' else identity(row,cond)
                values=outcomes(path,expected=expected)
            else:values,path=baseline_result(r,cond)
            n=None if values is None else sum(values.values())
            cell=dict(id=model,condition=cond,successes=n,episodes=50,path=str(path))
            if values is not None:
                cell['ci95']=wilson(50,n)
                paired.extend(dict(id=model,condition=cond,task=i,success=v) for i,v in values.items())
                if cond=='L':cell.update(moving_successes=sum(values[i] for i in moving),moving_episodes=len(moving))
            cells.append(cell)
    save(DEST/'results.json',dict(cells=cells,paired_outcomes=paired))
    lines=['# C6 noise and real L comparison','',
           'Fixed epoch5, CEM adaptive ON, default color,50 paired tasks,seed100,horizon25,max20 replans. D0 is a user-requested gate exception. All models share the same targets within each condition.',
           '', '| Model | Clean | SNP1 | SNP5 | L |','|---|---:|---:|---:|---:|']
    for model in ('D0','C0','C6','C7'):
        sub=[c for c in cells if c['id']==model]
        lines.append('| '+model+' | '+' | '.join('pending' if c['successes'] is None else f"{c['successes']}/50 ({2*c['successes']}%)" for c in sub)+' |')
    lines+=['','SNP settings sample salt/pepper separately, not exact total corrupted-pixel percentages. Real L changes geometry/physics and replay-generated goals; clean versus L is not a pure visual-shift comparison. No adaptation OFF control is added. One training seed; use paired task outcomes for comparisons.','']
    (DEST/'report.md').write_text('\n'.join(lines))


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',default='1');p.add_argument('--report-only',action='store_true');args=p.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'.worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=json.loads((OUT/'manifest.json').read_text());row=next(r for r in rows if r['id']=='C6')
        summarize(rows)
        if args.report_only:return
        audit=json.loads((SHAPE_ROOT/'task_audit.json').read_text())
        assert sha256(TARGETS)==audit['source_sha256']
        assert sha256(target('L'))==audit['l_target_sha256']
        assert sha256(Path(row['output'])/'checkpoints/model_5.pth')==identity(row,'L')['checkpoint_sha256']
        save(DEST/'protocol.json',dict(jobs=[identity(row,c) for c in CONDITIONS],queue_policy='Wait for active all16 fill-in deployments, then GPU headroom',gpu=args.gpu))
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
        for cond in CONDITIONS:
            path=DEST/cond;expected=identity(row,cond)
            if outcomes(path,expected=expected) is not None:continue
            while True:
                f=OUT/'deployment_all16/status.json'
                state=json.loads(f.read_text()) if f.exists() else {}
                if state.get('state') not in ('running','waiting_for_gpu'):break
                save(DEST/'status.json',dict(state='waiting_for_all16_fill_in',condition=cond,blocking_job=state.get('job'),updated_unix=time.time()))
                time.sleep(30)
            save(DEST/'status.json',dict(state='waiting_for_gpu',condition=cond,updated_unix=time.time()))
            wait_headroom(args.gpu)
            path.mkdir(parents=True,exist_ok=True)
            save(DEST/'status.json',dict(state='running',condition=cond,updated_unix=time.time()))
            print('Starting C6',cond,flush=True)
            for attempt in range(2):
                (path/'complete.json').unlink(missing_ok=True);(path/'per_iter_logs.json').unlink(missing_ok=True)
                rc=run_command(command(row,cond,path),path/'eval.log',env)
                if rc==0 and outcomes(path,require_marker=False) is not None:
                    save(path/'complete.json',expected);break
                if attempt==0:time.sleep(30)
            else:raise RuntimeError(f'C6 {cond} failed after2 attempts')
            summarize(rows)
        save(DEST/'status.json',dict(state='complete',updated_unix=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as error:
        if not isinstance(error,BlockingIOError):save(DEST/'status.json',dict(state='failed',error=str(error),updated_unix=time.time()))
        raise
