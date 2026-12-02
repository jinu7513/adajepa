"""Fill missing all16 CEM-ON SNP1/SNP5/L cells, reusing validated results."""
import argparse,fcntl,json,os,time
from pathlib import Path
from scripts.factorial16 import OUT,sha256,run_command
from scripts.adaptation_gain import save,wait_headroom
from scripts.report_factorial16 import outcomes
from scripts.eval_baseline_shape_noise import command,identity as base_identity,result as baseline
from scripts.eval_d7_shape_noise import result as d7_result
from scripts.eval_c46_shape_noise import result as c46_result
from scripts.eval_c6_shape_noise import identity as c6_identity,DEST as C6_ROOT
DEST=OUT/'robustness_suite_20261201/deployment'
CONDITIONS=['snp1','snp5','L']
ORDER=['D4','D5','D6','C4','C5','C6','D0','C0','D7','C7','D2','C2','D3','C3','D1','C1']

def identity(row,condition):
 return dict(base_identity(row,condition),protocol='all16-robustness-cem-on-v1',gate_exception='All16 explicitly requested; keep original gate label')

def result(row,condition):
 name=row['id'];v=None;p=None
 if name in ['D0','C0','C7']:v,p=baseline(row,condition)
 elif name=='D7':v,p=d7_result(row,condition)
 elif name in ['C4','C5','C6']:
  if condition in ['snp5','L']:v,p=c46_result(row,condition)
  elif name=='C6':
   p=C6_ROOT/condition;v=outcomes(p,expected=c6_identity(row,condition))
 if v is not None:return v,p,'reused'
 p=DEST/name/condition
 return outcomes(p,expected=identity(row,condition)),p,'new'

def report(rows):
 cells=[];lines=['# All16 SNP1 / SNP5 / real L','', 'CEM,adaptive ON,epoch5,50 tasks per condition. SNP levels apply to salt and pepper separately. L changes actual geometry and dynamics. Gate-rejected checkpoints retained.','', '| Model | SNP1 | SNP5 | L |','|---|---:|---:|---:|']
 for row in rows:
  values=[]
  for c in CONDITIONS:
   v,p,origin=result(row,c);n=None if v is None else sum(v.values());cells.append(dict(id=row['id'],condition=c,successes=n,episodes=50,source=str(p),origin=origin,outcomes=v));values.append('pending' if n is None else f'{n}/50 ({2*n}%)')
  lines.append('| '+row['id']+' | '+' | '.join(values)+' |')
 complete=sum(c['successes'] is not None for c in cells)
 lines+=['',f'Completed: {complete}/48. No GD or all-model adaptive-OFF expansion is implied. One training seed.','']
 save(DEST/'results.json',dict(completed=complete,total=48,cells=cells));(DEST/'report.md').write_text('\n'.join(lines));return complete

def main():
 p=argparse.ArgumentParser();p.add_argument('--report-only',action='store_true');a=p.parse_args();DEST.mkdir(parents=True,exist_ok=True);rows=json.loads((OUT/'manifest.json').read_text())
 if a.report_only:print(report(rows));return
 with (DEST/'.worker.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);report(rows)
  save(DEST/'protocol.json',dict(order=ORDER,conditions=CONDITIONS,gpu=1,planner='CEM',adaptive=True,training_seed=0,evaluation_seed=100,episodes=50))
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',SDL_VIDEODRIVER='dummy',WANDB_MODE='offline',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
  # SNP5 and L contrasts first, then SNP1 fill-in.
  for conditions in [['snp5','L'],['snp1']]:
   for name in ORDER:
    row=next(r for r in rows if r['id']==name)
    for c in conditions:
     v,path,_=result(row,c)
     if v is not None:continue
     expected=identity(row,c);assert sha256(Path(row['output'])/'checkpoints/model_5.pth')==expected['checkpoint_sha256']
     save(DEST/'status.json',dict(state='waiting_for_gpu',job=f'{name}/{c}',updated_unix=time.time()));wait_headroom('1')
     save(DEST/'status.json',dict(state='running',job=f'{name}/{c}',updated_unix=time.time()))
     cmd=command(row,c,path)+['planner.max_iter=20'];print('Starting',name,c,flush=True)
     rc=run_command(cmd,path/'eval.log',env)
     if rc or outcomes(path,require_marker=False) is None:raise RuntimeError(f'{name}/{c} failed: {rc}')
     save(path/'complete.json',expected);report(rows)
  assert report(rows)==48;save(DEST/'status.json',dict(state='complete',updated_unix=time.time()))
if __name__=='__main__':
 try:main()
 except Exception as e:
  if not isinstance(e,BlockingIOError):save(DEST/'status.json',dict(state='failed',error=repr(e)))
  raise
