"""User-requested S7 CEM-ON SNP5/L/SNP1; never retrain or alter upstream workers."""
import argparse,fcntl,json,os,subprocess,time
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from scripts.factorial16 import OUT,ROOT,sha256,run_command
from scripts.adaptation_gain import save
from scripts.eval_baseline_shape_noise import command,identity as base_identity,target,SHAPE_ROOT
from scripts.robustness_suite.deploy import result as reference_result
from scripts.report_factorial16 import outcomes,wilson
DEST=OUT/'same_window_ood_20261202'
ORDER=['snp5','L','snp1']
def now():return datetime.now(ZoneInfo('America/New_York')).isoformat()
def rows():
 original=json.loads((OUT/'manifest.json').read_text());same=json.loads((OUT/'same_window_controls/manifest.json').read_text())
 return {name:next(r for r in original+same if r['id']==name) for name in ['D7','S7','C7']}
def identity(row,c):
 return dict(base_identity(row,c),protocol='same-window-S7-ood-cem-on-v1',gate_exception='User requested S7 matched SNP/L evaluation; preserve original selection',num_samples=200,topk=30,optimization_steps=10)
def cmd(row,c,path):return command(row,c,path)+['planner.max_iter=20']
def validate():
 rr=rows();s7=rr['S7'];cp=Path(s7['output'])/'checkpoints/model_5.pth';audit=json.loads((SHAPE_ROOT/'task_audit.json').read_text())
 assert sha256(target('snp5'))==audit['source_sha256'];assert sha256(target('L'))==audit['l_target_sha256']
 jobs=[]
 for c in ORDER:
  expected=identity(s7,c);assert sha256(cp)==expected['checkpoint_sha256']
  for name in ['D7','C7']:
   values,p,_=reference_result(rr[name],c);assert values is not None,(name,c)
   ref=json.loads((p/'complete.json').read_text());assert ref['target_sha256']==expected['target_sha256'],(name,c,'targets')
  jobs.append(dict(condition=c,identity=expected,command=cmd(s7,c,DEST/'S7'/c)))
 return dict(created_protocol='2026-12-02',description='S7 matched existing D7/C7 CEM adaptive-ON only; no training',order=ORDER,jobs=jobs,selection_sha256=sha256(Path(s7['output'])/'selection.json'),source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),ROOT/'scripts/eval_baseline_shape_noise.py',ROOT/'planning/adajepa_mpc.py',ROOT/'planning/cem.py',ROOT/'conf/adajepa_plan_cem_pushobj.yaml']})
def report():
 rr=rows();cells=[];lines=['# D7 / S7 / C7 — matched SNP and real L deployment','',f'Updated: {now()}','', 'Epoch5, CEM200 candidates/top30/10 iterations, adaptive ON (predictor last block+LN; frozen encoder),50 paired tasks, seed100, horizon25,max20 replans. SNP1/SNP5 settings apply to salt and pepper separately. L changes actual geometry and dynamics.','', '|Model|SNP1|SNP5|Real L|','|---|---:|---:|---:|']
 for name in ['D7','S7','C7']:
  entries=[]
  for c in ['snp1','snp5','L']:
   if name=='S7':p=DEST/'S7'/c;values=outcomes(p,expected=identity(rr[name],c))
   else:values,p,_=reference_result(rr[name],c)
   n=None if values is None else sum(values.values());record=dict(model=name,condition=c,successes=n,episodes=50,path=str(p),outcomes=values)
   if values is not None:record['wilson95']=wilson(50,n)
   cells.append(record);entries.append('pending' if n is None else f'{n}/50 ({n*2}%)')
  lines.append('|'+name+'|'+'|'.join(entries)+'|')
 done=sum(r['successes'] is not None for r in cells if r['model']=='S7');lines+=['',f'S7 completed: {done}/3. References are reused only after checkpoint/target completion checks. One encoder training seed; these tasks are not seed replication.','']
 save(DEST/'results.json',dict(updated_at=now(),S7_completed=done,S7_total=3,cells=cells));(DEST/'report.md').write_text('\n'.join(lines));return done

def complete_outcomes(path):
 v=outcomes(path,require_marker=False)
 if v is None:return None
 logs=[json.loads(x) for x in (path/'logs.json').read_text().splitlines() if x.strip()];final=[r for r in logs if 'final_eval/success_rate' in r]
 if not final or abs(final[-1]['final_eval/success_rate']-sum(v.values())/50)>1e-6:return None
 last={}
 for line in (path/'per_iter_logs.json').read_text().splitlines():
  r=json.loads(line);last[int(r['sample_idx'])]=r
 if any(not r['success'] and r['step']!=20 for r in last.values()):return None
 return v

def status(state,**kwargs):save(DEST/'status.json',dict(state=state,updated_at=now(),**kwargs))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--gpu',type=int,default=2);ap.add_argument('--validate-only',action='store_true');ap.add_argument('--report-only',action='store_true');a=ap.parse_args();DEST.mkdir(exist_ok=True,parents=True)
 if a.report_only:print(report());return
 protocol=validate()
 if a.validate_only:print(json.dumps(protocol,indent=2));return
 with (DEST/'.worker.lock').open('a') as own:
  fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
  p=DEST/'protocol.json'
  if p.exists() and json.loads(p.read_text())!=protocol:raise RuntimeError('Immutable protocol changed')
  if not p.exists():save(p,protocol)
  report()
  with (OUT/f'.worker-gpu{a.gpu}.lock').open('a') as lock:
   while True:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
    except BlockingIOError:status('waiting_for_gpu_reservation',gpu=a.gpu);time.sleep(15)
   while True:
    used=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
    if used<1000:break
    status('waiting_for_gpu_headroom',gpu=a.gpu,used_mib=used);time.sleep(15)
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
   row=rows()['S7']
   for job in protocol['jobs']:
    c=job['condition'];path=DEST/'S7'/c;expected=job['identity']
    if outcomes(path,expected=expected) is not None:continue
    if path.exists() and any(path.iterdir()):raise RuntimeError(f'Incomplete prior output retained: {path}; inspect before retry')
    assert sha256(Path(row['output'])/'checkpoints/model_5.pth')==expected['checkpoint_sha256']
    status('running',gpu=a.gpu,condition=c,path=str(path),started_at=now(),pid=os.getpid());start=time.monotonic();print('START',c,now(),flush=True)
    rc=run_command(job['command'],path/'eval.log',env)
    if rc or complete_outcomes(path) is None:raise RuntimeError(f'{c} incomplete or failed rc={rc}; see {path}')
    assert sha256(Path(row['output'])/'selection.json')==protocol['selection_sha256']
    assert sha256(Path(row['output'])/'checkpoints/model_5.pth')==expected['checkpoint_sha256']
    save(path/'complete.json',expected);save(path/'timing.json',dict(finished_at=now(),seconds=time.monotonic()-start));report();print('DONE',c,now(),flush=True)
   assert report()==3;status('complete',gpu=a.gpu,completed=3)
if __name__=='__main__':
 try:main()
 except Exception as error:
  if not isinstance(error,BlockingIOError):status('failed',error=repr(error))
  raise
