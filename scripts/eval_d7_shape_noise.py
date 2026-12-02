"""D7 SNP1/SNP5 adaptive-ON CEM; reuse completed real-L deployment."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
from scripts.factorial16 import OUT,evaluation_identity,sha256,run_command
from scripts.eval_baseline_shape_noise import command,identity as base_identity,result as baseline_result,target
from scripts.eval_c7_lshape import identity as shape_identity,DEST as L_ROOT
from scripts.adaptation_gain import save,wait_headroom
from scripts.report_factorial16 import outcomes,wilson

DEST=OUT/'D7/shape_noise_study'


def identity(row,condition):
    value=base_identity(row,condition)
    value.update(protocol='d7-shape-noise-v1',gate_exception=None)
    return value


def result(row,condition):
    if row['id']!='D7':return baseline_result(row,condition)
    if condition=='clean':
        path=Path(row['output'])/'eval/default';expected=evaluation_identity(row)
    elif condition=='L':
        path=Path(row['output'])/'shape_L_study/L/on';expected=shape_identity(row,'L',True)
    else:path=DEST/condition;expected=identity(row,condition)
    return outcomes(path,expected=expected),path


def summarize(rows):
    cells=[];paired=[];values={}
    for row in rows:
        for condition in ('clean','snp1','snp5','L'):
            v,path=result(row,condition);values[row['id'],condition]=v
            n=None if v is None else sum(v.values())
            c=dict(id=row['id'],condition=condition,successes=n,episodes=50,path=str(path))
            if v is not None:c.update(ci95=wilson(50,n),outcomes=v)
            cells.append(c)
    for condition in ('clean','snp1','snp5','L'):
        a,b=values['D7',condition],values['C7',condition]
        if a is not None and b is not None:paired.append(dict(condition=condition,c7_minus_d7_pp=2*(sum(b.values())-sum(a.values())),c7_only=sum(b[i] and not a[i] for i in a),d7_only=sum(a[i] and not b[i] for i in a)))
    save(DEST/'results.json',dict(cells=cells,paired_d7_c7=paired))
    lines=['# D7 salt and pepper and real L deployment','',
           'CEM adaptive ON,epoch5,50 paired tasks,seed100,horizon25,max20 replans,default object color. D7 clean/L and existing baselines reused only with matching identities.',
           '', '| Model | Clean T | SNP1 | SNP5 | Real L |','|---|---:|---:|---:|---:|']
    for row in rows:
        sub=[c for c in cells if c['id']==row['id']]
        lines.append('| '+row['id']+' | '+' | '.join('pending' if c['successes'] is None else f"{c['successes']}/50 ({2*c['successes']}%)" for c in sub)+' |')
    lines+=['','SNP1/5 sample salt and pepper separately at0.01/0.05 with replacement,seed20261126,on initial/goal/feedback. Not exact1%/5% total corrupted pixels. L changes physics and replay-generated goals; only within-condition tasks are paired. D0 is a gate-exception baseline. One training seed; no D7 adaptive-OFF noise/L evaluation is added by this request.','']
    (DEST/'report.md').write_text('\n'.join(lines))


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',default='1');p.add_argument('--report-only',action='store_true');args=p.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    with (DEST/'.worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        original=json.loads((OUT/'manifest.json').read_text());rows=[next(r for r in original if r['id']==id) for id in ('D0','C0','D7','C7')];row=rows[2]
        summarize(rows)
        if args.report_only:return
        save(DEST/'protocol.json',dict(jobs=[identity(row,c) for c in ('snp1','snp5')],reuse_L_path=str(Path(row['output'])/'shape_L_study/L/on'),queue_policy='after prioritized C5/C7 OOD and C4-C7 default/red ON/OFF',gpu=args.gpu))
        if sha256(Path(row['output'])/'checkpoints/model_5.pth')!=evaluation_identity(row)['checkpoint_sha256']:raise RuntimeError('Changed checkpoint')
        if sha256(target('clean'))!=row['evaluation_targets_sha256']:raise RuntimeError('Changed T targets')
        while True:
            p=OUT/'c5_c7_adaptive_ood/status.json';s=json.loads(p.read_text()) if p.exists() else {}
            if s.get('state')=='complete' and s.get('c4567_completed_cells')==16:break
            save(DEST/'status.json',dict(state='waiting_for_priority_adaptive_comparisons',priority_state=s.get('state'),updated_unix=time.time()))
            time.sleep(30)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.gpu,WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
        for condition in ('snp1','snp5'):
            v,path=result(row,condition)
            if v is not None:continue
            save(DEST/'status.json',dict(state='waiting_for_gpu',condition=condition,updated_unix=time.time()))
            wait_headroom(args.gpu);path.mkdir(parents=True,exist_ok=True)
            save(DEST/'status.json',dict(state='running',condition=condition,updated_unix=time.time()))
            print('Starting D7',condition,flush=True)
            for attempt in range(2):
                (path/'complete.json').unlink(missing_ok=True);(path/'per_iter_logs.json').unlink(missing_ok=True)
                rc=run_command(command(row,condition,path),path/'eval.log',env)
                if rc==0 and outcomes(path,require_marker=False) is not None:save(path/'complete.json',identity(row,condition));break
                if attempt==0:time.sleep(30)
            else:raise RuntimeError(f'D7 {condition} failed after2 attempts')
            summarize(rows)
        save(DEST/'status.json',dict(state='complete',updated_unix=time.time()))

if __name__=='__main__':
    try:main()
    except Exception as error:
        if not isinstance(error,BlockingIOError):save(DEST/'status.json',dict(state='failed',error=str(error),updated_unix=time.time()))
        raise
