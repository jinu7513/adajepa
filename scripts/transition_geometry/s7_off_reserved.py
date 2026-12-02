"""Run the existing S7 OFF cells inside the long queue's exclusive GPU reservation.
CUDA_VISIBLE_DEVICES is assigned by the owning worker. No nested GPU lock.
"""
import fcntl,json,os,time
from pathlib import Path
from scripts.factorial16 import OUT,sha256,run_command
from scripts.adaptation_gain import save
from scripts.eval_baseline_shape_noise import command,identity
from scripts.report_factorial16 import outcomes

def main():
 d=OUT/'transition_geometry_followup/20261201_v1/s7_off';d.mkdir(parents=True,exist_ok=True)
 with (d/'.worker.lock').open('a') as own:
  fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
  row=next(x for x in json.loads((OUT/'same_window_controls/manifest.json').read_text()) if x['id']=='S7');cp=Path(row['output'])/'checkpoints/model_5.pth'
  assert os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1'
  env=dict(os.environ,WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
  for color in ['default','redBlock']:
   path=d/color;expected=dict(identity(row,'clean'),protocol='s7-off-followup-v1',adaptive=False,adapt_steps=0,adapt_lr=0.,color=color,gate_exception='Fixed epoch5, preserve original gate')
   if outcomes(path,expected=expected) is not None:continue
   assert sha256(cp)==expected['checkpoint_sha256']
   if (path/'per_iter_logs.json').exists():raise RuntimeError('Interrupted result requires inspection; preserve output')
   cmd=[x for x in command(row,'clean',path) if not x.startswith(('planner.adapt.steps=','planner.adapt.lr=','env_kwargs_override='))];cmd+=['planner.adapt.steps=0','planner.adapt.lr=0','planner.max_iter=20','env_kwargs_override='+('{color: Red}' if color=='redBlock' else 'null')]
   save(d/'status.json',dict(state='running',color=color,gpu=os.environ['CUDA_VISIBLE_DEVICES'],shared=False,queue_owned=True,updated_unix=time.time()))
   rc=run_command(cmd,path/'eval.log',env)
   if rc or outcomes(path,require_marker=False) is None:save(d/'status.json',dict(state='failed',color=color,exit_code=rc));raise RuntimeError('S7 OFF evaluation failed')
   assert sha256(cp)==expected['checkpoint_sha256'];save(path/'complete.json',expected)
  save(d/'status.json',dict(state='complete',gpu=os.environ['CUDA_VISIBLE_DEVICES'],shared=False,queue_owned=True,updated_unix=time.time()))
if __name__=='__main__':main()
