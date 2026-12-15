"""28 authorized joint-training repeats, same pretrained initialization; no deployment."""
import argparse,copy,fcntl,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
LIVE=Path('/home/jinwoo/adajepa-two-track')
sys.path.insert(0,str(LIVE))
OUT=LIVE/'two_track_outputs/seed0_a5500/factorial16'
DEST=OUT/'joint_training_seeds_20261214'
QUEUE=Path('/home/jinwoo/adajepa-visual-robustness/joint_queue_20261214')
PYTHON='/home/jinwoo/.venvs/adajepa/bin/python'
MODELS=('C6', 'D6', 'C4', 'D4', 'C5', 'D5', 'C0', 'S0', 'C2', 'D2', 'C3', 'D3', 'C1', 'D1');SEEDS=(1,2)
def read(p):return json.loads(Path(p).read_text())
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+f'.{os.getpid()}.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def immutable(p,x):
 p=Path(p)
 if p.exists():
  if read(p)!=x:raise RuntimeError('Immutable input differs: '+str(p))
 else:save(p,x)
def make_row(original,seed):
 if original['id'] not in MODELS or seed not in SEEDS:raise ValueError('Outside authorized scope')
 r=copy.deepcopy(original);r.update(seed=seed,epochs=5,checkpoint_epochs=[3,5],output=str(DEST/f'seed{seed}'/original['id']))
 return r
def command(r):
 mode={'default_only':'default_only','cross_window':'cross_window_random','same_window_random':'same_window_random'}[r['appearance']]
 return [PYTHON,'train.py','--config-name','train','env=pusht_cross_color','encoder=scratch_resnet_gem','predictor=vit','+experiment/factorial16=base',f"training.initial_checkpoint={r['initialization']}",f"training.seed={r['seed']}",'training.epochs=5','training.checkpoint_epochs=[3,5]',f'training.color_pair_mode={mode}',f"training.factorial_inverse_weight={r['inverse_weight']}",f"training.factorial_sigreg_weight={r['sigreg_weight']}",f"model.forward_mode={r['forward']}",'env.dataset.validation_color_domain=null','+wandb_project=adajepa_factorial16',f"+wandb_run_name=factorial16-{r['id']}-seed{r['seed']}",f"hydra.run.dir={r['output']}"]
def prepare():
 DEST.mkdir(parents=True,exist_ok=True)
 with (DEST/'.prepare.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  originals=read(OUT/'manifest.json')+read(OUT/'same_window_controls/manifest.json')
  refs={m:next(r for r in originals if r['id']==m) for m in MODELS};pinned={};seed0=[]
  for m,r in refs.items():
   assert r['seed']==0
   source=Path(r['initialization']);assert digest(source)==r['initialization_sha256'];pinned[str(source)]=r['initialization_sha256']
   for split,files in r['split_sha256'].items():
    for name,h in files.items():
     p=Path(r['data_root'])/split/name
     if str(p) not in pinned:assert digest(p)==h;pinned[str(p)]=h
   base=Path(r['output']);sel=read(base/'selection.json');cp=base/'checkpoints/model_5.pth';h=digest(cp)
   assert h==sel['checkpoint_metrics']['5']['sha256']
   seed0.append(dict(model=m,seed=0,checkpoint=str(cp),sha256=h,selection=sel['selected_epoch'],config_sha256=digest(base/'hydra.yaml')))
  source_cfg=Path(next(iter(refs.values()))['initialization']).parents[1]/'hydra.yaml'
  pinned[str(source_cfg)]=digest(source_cfg)
  for folder in ['models','datasets','conf']:
   for p in (LIVE/folder).rglob('*'):
    if p.is_file() and p.suffix in ['.py','.yaml']:pinned[str(p)]=digest(p)
  for rel in ['train.py','utils.py','preprocessor.py','scripts/select_factorial16.py','scripts/factorial16.py','plan.py']:
   p=LIVE/rel;pinned[str(p)]=digest(p)
  rows=[make_row(refs[m],s) for group in (MODELS[:6],MODELS[6:]) for s in SEEDS for m in group]
  protocol=dict(protocol='pusht-joint-training-seeds-20261214',models=MODELS,new_seeds=SEEDS,total_seeds=[0,1,2],epochs=5,checkpoint_epochs=[3,5],rows=rows,seed0_reused=seed0,pinned_files=pinned,runner_sha256=digest(__file__),scope='Joint encoder/predictor repeats from common pretrained checkpoint; training plus original TRAIN-color gate diagnostic only; no deployment',selection='Fixed epoch5 for comparison; preserve gate outcome, no red selection',queue_policy='Dedicated GPU1/2 queue; never preempt running jobs')
  # JSON roundtrip makes idempotency independent of tuple/list serialization.
  protocol=json.loads(json.dumps(protocol));immutable(DEST/'protocol.json',protocol)
  for seed in SEEDS:
   immutable(DEST/f'seed{seed}'/'execution_protocol.json',dict(training_epochs=5,checkpoint_epochs=[3,5],deployment_epoch=5,reason='Fixed epoch5 joint-training repetition; original TRAIN-color gate retained, no deployment registered'))
  runner=DEST/'runner.py'
  if runner.exists():assert digest(runner)==protocol['runner_sha256']
  else:shutil.copyfile(__file__,runner)
  return protocol

def register():
 p=read(DEST/'protocol.json');assert digest(DEST/'runner.py')==p['runner_sha256'];jobs=[]
 for i,r in enumerate(p['rows']):
  cid=f"pusht_joint_seed{r['seed']}_{r['id']}"
  jobs.append(dict(id=cid,family='pusht_joint',kind='training',priority=200+i,command=[PYTHON,'-u',str(DEST/'runner.py'),'run','--cell',cid],cwd=str(LIVE),completion=str(Path(r['output'])/'complete.json'),completion_kind='json_complete',env={'ADAJEPA_QUEUE_OWNS_GPU':'1','DATASET_DIR':str(Path(r['data_root']).parent)},depends=[],authorization='Explicit December14 user request: remaining 14 PushT models total3 joint-training seeds, reuse0 and add1/2,5epochs each. No deployment expansion.'))
 immutable(QUEUE/'pusht_joint_training_seeds_jobs.json',jobs);return jobs

def validate_inputs(p):
 if digest(__file__)!=p['runner_sha256']:raise RuntimeError('Runner changed')
 for path,h in p['pinned_files'].items():
  if digest(path)!=h:raise RuntimeError('Pinned input changed: '+path)

def validate_checkpoint(p,epoch):
 import torch
 c=torch.load(p,map_location='cpu',weights_only=False)
 if int(c.get('epoch',-1))!=epoch or int(c.get('optimizer_steps',0))<=0 or c.get('partial_batch') not in (None,0):raise ValueError('Checkpoint not a completed training epoch')
 if c.get('encoder') is None or c.get('predictor') is None:raise ValueError('Missing trained modules')
 return dict(epoch=epoch,optimizer_steps=int(c['optimizer_steps']),sha256=digest(p))

def run(cid):
 p=read(DEST/'protocol.json');r=next(r for r in p['rows'] if f"pusht_joint_seed{r['seed']}_{r['id']}"==cid)
 if os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')!='1':raise RuntimeError('Exclusive queue admission required')
 gpu=os.environ.get('CUDA_VISIBLE_DEVICES');st=read(QUEUE/'jobs'/cid/'status.json')
 if gpu not in ('0','1','2') or st.get('state')!='running' or st.get('pid')!=os.getppid() or str(st.get('gpu'))!=gpu:raise RuntimeError('Queue parent/assignment mismatch')
 validate_inputs(p);run=Path(r['output']);run.mkdir(parents=True,exist_ok=True)
 with (run/'.run.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (run/'complete.json').exists():
   assert read(run/'complete.json')['protocol_sha256']==digest(DEST/'protocol.json');return
  if any(x.name!='.run.lock' for x in run.iterdir()):raise RuntimeError('Prior partial output retained; inspect before retry')
  if shutil.disk_usage(DEST).free<12*1024**3:raise RuntimeError('Need12GiB free')
  start=time.time();save(run/'execution.json',dict(row=r,command=command(r),started=start,gpu=gpu))
  with (run/'train.log').open('w') as log:rc=subprocess.run(command(r),cwd=LIVE,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT).returncode
  if rc:raise RuntimeError(f'Training failed rc={rc}; retained output')
  checkpoints={str(e):validate_checkpoint(run/f'checkpoints/model_{e}.pth',e) for e in [3,5]}
  # Keep training completion distinct from a failed diagnostic gate execution.
  save(run/'training_complete.json',dict(state='complete',model=r['id'],seed=r['seed'],checkpoints=checkpoints,elapsed_seconds=time.time()-start))
  with (run/'selection.log').open('w') as log:rc=subprocess.run([PYTHON,'-m','scripts.select_factorial16',str(run)],cwd=LIVE,env=os.environ.copy(),stdout=log,stderr=subprocess.STDOUT).returncode
  if rc:raise RuntimeError('Training complete but original gate diagnostic failed; retained outputs')
  selection=read(run/'selection.json');validate_inputs(p)
  assert selection['checkpoint_metrics']['5']['sha256']==checkpoints['5']['sha256']
  save(run/'complete.json',dict(state='complete',protocol_sha256=digest(DEST/'protocol.json'),model=r['id'],training_seed=r['seed'],epochs=5,checkpoints=checkpoints,original_gate_selected_epoch=selection['selected_epoch'],deployment='not run',elapsed_seconds=time.time()-start))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','register','run']);ap.add_argument('--cell');a=ap.parse_args()
 if a.mode=='prepare':print('Prepared',len(prepare()['rows']),'training runs')
 elif a.mode=='register':print('Registered',len(register()),'training runs')
 else:run(a.cell)
