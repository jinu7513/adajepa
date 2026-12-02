"""Deferred S7 OFF controls; never relaunch S training or ON deployment."""
import argparse,fcntl,json,os,time
from pathlib import Path
from scripts.factorial16 import OUT,sha256,run_command
from scripts.adaptation_gain import save,wait_headroom
from scripts.eval_baseline_shape_noise import command,identity
from scripts.report_factorial16 import outcomes

def main():
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);a=p.parse_args();d=a.dest/'s7_off';d.mkdir(parents=True,exist_ok=True)
    with (d/'.worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows=json.loads((OUT/'same_window_controls/manifest.json').read_text());row=next(r for r in rows if r['id']=='S7')
        while True:
            s=Path(row['output'])/'status.json';state=json.loads(s.read_text()) if s.exists() else {}
            if state.get('state')=='complete':break
            save(d/'status.json',dict(state='pending',reason='Waiting for existing S7 training, ON evaluations and probe',upstream=state.get('state'),updated_unix=time.time()));time.sleep(60)
        # Share the GPU reservation with training and other evaluation workers.
        with (OUT/'.worker-gpu1.lock').open('a') as gpu_lock:
            fcntl.flock(gpu_lock,fcntl.LOCK_EX)
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            for color in ['default','redBlock']:
                path=d/color;expected=dict(identity(row,'clean'),protocol='s7-off-followup-v1',adaptive=False,adapt_steps=0,adapt_lr=0.,color=color,gate_exception='Fixed epoch5, preserve original gate')
                if outcomes(path,expected=expected) is not None:continue
                assert sha256(Path(row['output'])/'checkpoints/model_5.pth')==expected['checkpoint_sha256']
                wait_headroom('1');save(d/'status.json',dict(state='running',color=color,updated_unix=time.time()))
                cmd=[x for x in command(row,'clean',path) if not x.startswith(('planner.adapt.steps=','planner.adapt.lr=','env_kwargs_override='))]
                cmd+=['planner.adapt.steps=0','planner.adapt.lr=0','planner.max_iter=20','env_kwargs_override='+('{color: Red}' if color=='redBlock' else 'null')]
                rc=run_command(cmd,path/'eval.log',env)
                if rc or outcomes(path,require_marker=False) is None:
                    save(d/'status.json',dict(state='failed',color=color,exit_code=rc));return
                save(path/'complete.json',expected)
        save(d/'status.json',dict(state='complete',updated_unix=time.time()))
if __name__=='__main__':main()
