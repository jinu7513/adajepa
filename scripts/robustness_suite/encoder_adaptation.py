"""C7 encoder-only and encoder+predictor controls, retaining existing P/OFF."""
import json,os,time,fcntl,argparse
from pathlib import Path
from scripts.robustness_suite.expanded import (DEST as MATRIX, CONDITIONS, command as base_command,
    result as existing, identity as base_identity, gpu_reservation, environment, NOISE_QUEUE, S7_OFF, read)
from scripts.factorial16 import OUT,sha256,run_command
from scripts.adaptation_gain import save
from scripts.report_factorial16 import outcomes
DEST=OUT/'c7_encoder_adaptation_20261201'

def command(row,c,p,mode,path):
    cmd=base_command(row,c,p,True,path)
    cmd=[x for x in cmd if not x.startswith(('planner.adapt.finetune_encoder=','planner.adapt.finetune_predictor='))]
    return cmd+['planner.adapt.finetune_encoder=true',f'planner.adapt.finetune_predictor={str(mode=="both").lower()}',
        'planner.adapt.encoder_last_layer_only=false','planner.adapt.encoder_lr=0.00001']

def identity(row,c,p,mode):
    return dict(base_identity(row,c,p,True),protocol='c7-encoder-adaptation-v1',mode=mode,
                encoder_scope='full SmallResNetGeM',encoder_lr=1e-5,predictor_scope='last block+norm' if mode=='both' else 'frozen')

def report(row):
    cells=[]
    for c in CONDITIONS:
        for p in ['cem','gd']:
            for mode in ['off','predictor','encoder','both']:
                if mode in ['off','predictor']:v,path,_=existing(row,c,p,mode=='predictor')
                else:
                    path=DEST/c/p/mode;v=outcomes(path,expected=identity(row,c,p,mode))
                cells.append(dict(condition=c,planner=p,mode=mode,successes=None if v is None else sum(v.values()),outcomes=v,source=str(path)))
    save(DEST/'results.json',dict(cells=cells,episodes=50,training_seed=0))
    lines=['# C7 adaptation location comparison','','Encoder: full SmallResNetGeM,lr1e-5. Predictor: last block+norm,lr5e-4. One update/replan,recent5. Existing OFF/P results reused. Encoder train-mode running buffers may also change; this is not a parameter-count-matched comparison.','',
           '| Condition | Planner | OFF | Predictor | Encoder | Both |','|---|---|---:|---:|---:|---:|']
    for c in CONDITIONS:
        for p in ['cem','gd']:
            vs=[x['successes'] for x in cells if x['condition']==c and x['planner']==p]
            lines.append('| '+' | '.join([c,p]+['pending' if v is None else f'{v}/50 ({2*v}%)' for v in vs])+' |')
    (DEST/'report.md').write_text('\n'.join(lines)+'\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--report-only',action='store_true');a=ap.parse_args()
    DEST.mkdir(exist_ok=True);row=next(r for r in read(OUT/'manifest.json') if r['id']=='C7')
    report(row)
    if a.report_only:return
    with (DEST/'.worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(DEST/'protocol.json',dict(jobs=[identity(row,c,p,m) for c in CONDITIONS for p in ['cem','gd'] for m in ['encoder','both']],source_sha256=sha256(Path(__file__))))
        for upstream in [NOISE_QUEUE/'status.json',S7_OFF]:
            while read(upstream).get('state')!='complete':
                if read(upstream).get('state')=='failed':raise RuntimeError(f'Upstream failed: {upstream}')
                save(DEST/'status.json',dict(state='waiting',upstream=str(upstream)));time.sleep(30)
        save(DEST/'status.json',dict(state='waiting_for_gpu_reservation',gpu=1))
        with gpu_reservation(1,'c7_encoder_adaptation'):
            assert sha256(Path(row['output'])/'checkpoints/model_5.pth')==identity(row,'default','cem','encoder')['checkpoint_sha256']
            for c in ['redBlock','default','snp5','L','snp1']:
                for p in ['cem','gd']:
                    for mode in ['encoder','both']:
                        path=DEST/c/p/mode;ident=identity(row,c,p,mode)
                        if outcomes(path,expected=ident) is not None:continue
                        if (path/'per_iter_logs.json').exists():raise RuntimeError(f'Interrupted attempt requires inspection: {path}')
                        save(DEST/'status.json',dict(state='running',condition=c,planner=p,mode=mode))
                        rc=run_command(command(row,c,p,mode,path),path/'eval.log',environment(1))
                        if rc or outcomes(path,require_marker=False) is None:raise RuntimeError(f'Evaluation failed: {path}')
                        save(path/'complete.json',ident);report(row)
        save(DEST/'status.json',dict(state='new_modes_complete',new_cells=20))
        while True:
            report(row)
            if all(c['successes'] is not None for c in read(DEST/'results.json')['cells']):break
            time.sleep(30)
        save(DEST/'status.json',dict(state='complete',cells=40))

if __name__=='__main__':
    try:main()
    except Exception as e:
        if not isinstance(e,BlockingIOError):save(DEST/'status.json',dict(state='failed',error=repr(e)))
        raise
