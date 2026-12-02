"""D7 real-L follow-up, with a separate four-model paired comparison."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

from scripts.factorial16 import OUT, TARGETS, evaluation_identity, run_command, sha256
from scripts.eval_c7_lshape import DEST as L_ROOT, command, identity
from scripts.eval_baseline_shape_noise import DEST as BASE_ROOT, result as baseline_result
from scripts.report_factorial16 import outcomes, wilson
from scripts.adaptation_gain import save, wait_headroom

DEST=OUT/'D7'/'shape_L_study'
COMPARISON=OUT/'shape_L_comparison'


def summarize(rows):
    audit=json.loads((L_ROOT/'task_audit.json').read_text())
    moving=[r['task'] for r in audit['tasks'] if r['shape']=='L' and (r['block_displacement_px']>=2 or r['block_rotation_rad']>=.02)]
    cells=[];all_values={}
    for row in rows:
        if row['id'] in ('D0','C0'):
            values,path=baseline_result(row,'L');clean,_=baseline_result(row,'clean')
        else:
            path=(DEST if row['id']=='D7' else L_ROOT)/'L/on'
            values=outcomes(path,expected=identity(row,'L',True))
            clean=outcomes(Path(row['output'])/'eval/default',expected=evaluation_identity(row))
        all_values[row['id']]=values
        cells.append(dict(id=row['id'],clean_successes=None if clean is None else sum(clean.values()),
                          l_successes=None if values is None else sum(values.values()),episodes=50,
                          moving_successes=None if values is None else sum(values[i] for i in moving),moving_episodes=len(moving),
                          ci95=None if values is None else wilson(50,sum(values.values())),path=str(path)))
    paired=[]
    for a,b in [('D0','C0'),('D7','C7')]:
        av,bv=all_values[a],all_values[b]
        if av is not None and bv is not None:
            paired.append(dict(comparison=f'{b} minus {a}',gain_pp=2*(sum(bv.values())-sum(av.values())),
                               b_only=sum(bv[i] and not av[i] for i in av),a_only=sum(av[i] and not bv[i] for i in av),
                               tasks=[dict(task=i,a=av[i],b=bv[i]) for i in av]))
    save(COMPARISON/'results.json',dict(rows=cells,paired_cross_window=paired,
                                     interaction_pp=paired[1]['gain_pp']-paired[0]['gain_pp'] if len(paired)==2 else None))
    lines=['# Real L: D0 / C0 / D7 / C7','',
           'CEM, adaptive ON, fixed epoch5, same50 L goals and per-episode seeds, horizon25,max20 replans. D0 was evaluated despite its original eligibility rejection. T/L have different replay-generated goals and difficulty; only within-L comparisons share exact tasks.',
           '', '| Model | Clean T | Real L | Moving L subset |','|---|---:|---:|---:|']
    for c in cells:
        def count(k,n=50):return 'pending' if c[k] is None else f"{c[k]}/{n} ({100*c[k]/n:.0f}%)"
        lines.append(f"| {c['id']} | {count('clean_successes')} | {count('l_successes')} | {count('moving_successes',c['moving_episodes'])} |")
    for p in paired:lines.append(f"\n{p['comparison']}: {p['gain_pp']:+} percentage points; positive-model-only {p['b_only']}, negative-model-only {p['a_only']}.")
    lines+=['','Single training seed and50 tasks; differences are descriptive. Cross-window changes both color exposure and source/target pairing. Successful L control does not prove contour reliance.','']
    (COMPARISON/'report.md').write_text('\n'.join(lines))


def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,default=1);p.add_argument('--report-only',action='store_true')
    args=p.parse_args();DEST.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((OUT/'manifest.json').read_text())
    rows=[next(r for r in manifest if r['id']==name) for name in ('D0','C0','D7','C7')]
    row=rows[2];summarize(rows)
    if args.report_only:return
    lock=(DEST/'.worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    expected=identity(row,'L',True)
    checkpoint=Path(row['output'])/'checkpoints/model_5.pth'
    assert sha256(checkpoint)==expected['checkpoint_sha256']
    audit=json.loads((L_ROOT/'task_audit.json').read_text())
    assert sha256(TARGETS)==audit['source_sha256']
    assert expected['target_sha256']==audit['l_target_sha256']
    if (DEST/'protocol.json').exists() and json.loads((DEST/'protocol.json').read_text())!=expected:
        raise RuntimeError('Protocol changed')
    save(DEST/'protocol.json',expected)
    output=DEST/'L/on'
    if outcomes(output,expected=expected) is None:
        # Finish the earlier baseline worker before adding another CEM process.
        while (BASE_ROOT/'status.json').exists():
            status=json.loads((BASE_ROOT/'status.json').read_text())
            if status['state'] in ('complete','failed'):break
            save(DEST/'status.json',dict(state='waiting_for_baseline_worker',waiting_on=status,updated_unix=time.time()))
            time.sleep(15)
        save(DEST/'status.json',dict(state='waiting_for_gpu_headroom',updated_unix=time.time()))
        wait_headroom(args.gpu)
        output.mkdir(parents=True,exist_ok=True)
        (output/'complete.json').unlink(missing_ok=True);(output/'per_iter_logs.json').unlink(missing_ok=True)
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(args.gpu),WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',
                 OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
        save(DEST/'status.json',dict(state='running',id='D7',condition='L',updated_unix=time.time()))
        print('Starting D7 real L, CEM adaptive ON,50 tasks',flush=True)
        rc=run_command(command(row,'L',True,output),output/'eval.log',env)
        if rc or outcomes(output,require_marker=False) is None:raise RuntimeError(f'Evaluation failed: {output}')
        save(output/'complete.json',expected)
    summarize(rows)
    save(DEST/'status.json',dict(state='complete',updated_unix=time.time()))


if __name__=='__main__':
    try:main()
    except Exception as e:
        if not isinstance(e,BlockingIOError):save(DEST/'status.json',dict(state='failed',error=str(e),updated_unix=time.time()))
        raise
