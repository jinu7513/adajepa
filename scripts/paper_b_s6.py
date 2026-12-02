"""Isolated bounded S6 control. Default prepares only; --run requires an idle GPU."""
import argparse,copy,fcntl,json,os,shutil,subprocess,sys,time
from pathlib import Path
LIVE=Path(os.environ.get('ADAJEPA_LIVE_ROOT','/home/jinwoo/adajepa-two-track'))
sys.path.insert(0,str(LIVE))
from scripts.factorial16 import OUT,TARGETS,sha256,train_command,run_command
from scripts.deploy_factorial16_all import command,identity
from scripts.report_factorial16 import outcomes
ROOT=OUT/'paper_b_s6_seed0'
def row_from_s7(s7):
 r=copy.deepcopy(s7);r.update(id='S6',forward='direct',output=str(ROOT/'S6'));return r
def immutable(path,value):
 encoded=json.dumps(value,indent=2,sort_keys=True)+'\n';path.parent.mkdir(parents=True,exist_ok=True)
 try:
  with path.open('x') as f:f.write(encoded)
 except FileExistsError:
  if path.read_text()!=encoded:raise RuntimeError('Immutable manifest mismatch: '+str(path))
def prepare():
 s7=next(r for r in json.loads((OUT/'same_window_controls/manifest.json').read_text()) if r['id']=='S7');r=row_from_s7(s7)
 assert (r['inverse_weight'],r['sigreg_weight'],r['epochs'],r['seed'])==(.1,.01,5,0)
 assert r['appearance']=='same_window_random' and r['checkpoint_epochs']==[3,5]
 immutable(ROOT/'manifest.json',r)
 immutable(ROOT/'execution_protocol.json',dict(training_epochs=5,checkpoint_epochs=[3,5],deployment_epoch=5,reason='Paper B S6 fixed-epoch protocol; preserve original gate'))
 return r
def stage(run,state,**kwargs):
 p=run/'worker_status.json';p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(dict(state=state,updated=time.time(),**kwargs),indent=2));tmp.replace(p)
def worker(r,gpu):
 run=Path(r['output']);run.mkdir(parents=True,exist_ok=True);handles=[]
 try:
  for p in [ROOT/'.worker.lock',OUT/f'.shared-eval-gpu{gpu}.lock',OUT/f'.worker-gpu{gpu}.lock']:
   f=p.open('a');handles.append(f)
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:stage(run,'ready_waiting_for_idle_gpu',blocker=str(p),gpu=gpu);return
  uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
  if any(line.split(',')[0].strip()==uuid for line in apps.splitlines()):stage(run,'ready_waiting_for_idle_gpu',blocker='active compute PID',gpu=gpu);return
  if shutil.disk_usage(ROOT).free<12*1024**3:raise RuntimeError('Need 12GiB free')
  assert sha256(r['initialization'])==r['initialization_sha256']
  assert sha256(TARGETS)==r['evaluation_targets_sha256']
  for split,files in r['split_sha256'].items():
   for name,digest in files.items():assert sha256(Path(r['data_root'])/split/name)==digest
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),DATASET_DIR=str(Path(r['data_root']).parent),WANDB_MODE='offline',SDL_VIDEODRIVER='dummy',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
  os.chdir(LIVE)
  def execute(cmd,log,label):
   stage(run,label,gpu=gpu)
   if run_command(cmd,log,env):raise RuntimeError('Failed stage '+label+'; outputs retained')
  if not all((run/f'checkpoints/model_{ep}.pth').exists() for ep in [3,5]):execute(train_command(r),run/'train.log','training_or_resuming')
  registry={str(ep):sha256(run/f'checkpoints/model_{ep}.pth') for ep in [3,5]};immutable(run/'checkpoint_hashes.json',registry)
  if not (run/'selection.json').exists():execute([sys.executable,'-m','scripts.select_factorial16',str(run)],run/'selection.log','original_gate_diagnostic')
  for color in ['default','redBlock']:
   dest=run/'deployment/cem'/color;expected=identity(r,'cem',color);expected.update(protocol='paper-b-S6-fixed-epoch5-v1',gate_exception='Bounded fixed-epoch S6 comparison; original gate retained')
   assert expected['checkpoint_sha256']==registry['5']
   if outcomes(dest,expected=expected) is not None:continue
   if dest.exists() and any(dest.iterdir()):raise RuntimeError('Partial evaluation retained; inspect before retry: '+str(dest))
   dest.mkdir(parents=True);execute(command(r,'cem',color,dest),dest/'eval.log','cem_'+color)
   values=outcomes(dest,require_marker=False);assert values is not None
   latest={}
   for line in (dest/'per_iter_logs.json').read_text().splitlines():
    item=json.loads(line);latest[int(item['sample_idx'])]=item
   assert all(x['success'] or x['step']==20 for x in latest.values())
   logs=[json.loads(x) for x in (dest/'logs.json').read_text().splitlines() if 'final_eval/success_rate' in x];assert logs and abs(logs[-1]['final_eval/success_rate']-sum(values.values())/50)<1e-8
   assert sha256(run/'checkpoints/model_5.pth')==registry['5'];immutable(dest/'complete.json',expected)
  stage(run,'complete',gpu=gpu)
 finally:
  for f in reversed(handles):f.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--gpu',type=int,choices=[0,1,2]);a=p.parse_args();r=prepare()
 if a.run:
  if a.gpu is None:p.error('--gpu required')
  worker(r,a.gpu)
 else:print(json.dumps({'state':'prepared','manifest':str(ROOT/'manifest.json'),'command':train_command(r)},indent=2))
if __name__=='__main__':main()
