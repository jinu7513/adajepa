from env5 import *
import datetime,zipfile
check()
inv=[]
def record(p):
 if not p.is_file():return
 keys=''
 if p.suffix in ('.pt','.pth') and zipfile.is_zipfile(p):
  with zipfile.ZipFile(p) as z:
   raw=z.read(next(k for k in z.namelist() if k.endswith('data.pkl')))
   keys=' '.join(k for k in ['encoder_optimizer','predictor_optimizer','optimizer_steps','rng_state','opt','scheduler','cuda','inverse'] if k.encode() in raw)
 inv.append(dict(file=str(p),bytes=p.stat().st_size,sha256=sha(p),metadata_tokens=keys))
for m,i in [('S7-SG',0),('C7-SG',0),('C7-ref',0),('S7-ref',0),('S6',2),('C0',2)]+[(m,i) for m in ['C7','S7','D7','S6','C6','D6','P50'] for i in range(3)]:
 d=directory(m,i)
 for f in ['hydra.yaml','execution.json','review_job.json','selection.json']:record(d/f)
 for p in (d/'checkpoints').glob('model_[1-5].pth'):
  dest=H/'retain'/f'{m}_{i}_{p.name}'
  dest.parent.mkdir(exist_ok=True)
  if not dest.exists() and shutil.disk_usage(H).free>40*1024**3:os.link(p,dest)
  record(p)
for p in K.glob('observations/*/*.pt'):record(p)
for d in [U,F,Y,N,G,D,R/'priority_update_20261218',W/'joint_deployment_20261214']:
 for p in d.iterdir():
  if p.suffix in ['.py','.md','.sh'] or p.name in ['manifest.json','tasks.csv','rollout_summary.csv','dispatch_snapshot.json','hypothesis_ledger.csv','source.json','planner.json','paired.txt','sg_epoch1.csv']:record(p)
for p in [V/'review.json',E/'queue.json',W/'priority17/policy.json',L/'plan.py',L/'planning/cem.py',L/'planning/objectives.py',H/'live']:record(p)
write(X/'inventory.csv',inv)
write(X/'hypothesis_crosswalk.csv',[dict(source='v4/hypothesis_ledger.csv',**r,v5={'H1':'provenance','H2':'separate gradients','H3':'physical probes','H5':'C0 rule','H6':'SG endpoints','C1':'decision geometry','C2':'cost null'}.get(r['claim'],'color transfer')) for r in rows(F/'hypothesis_ledger.csv')])
