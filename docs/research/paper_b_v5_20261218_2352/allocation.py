from env5 import *
from datetime import datetime
check()
sg=[json.loads(l)['epoch_wall_seconds'] for m in ['S7-SG','C7-SG'] for l in (V/'fits'/m/'epoch_metrics.jsonl').read_text().splitlines()]
hours=np.mean(sg)*5/3600
evaluations=[(datetime.fromisoformat(j['finished']).timestamp()-j['started'])/3600 for j in read(N/'manifest.json')['jobs'] if j['kind'] in ['default','redBlock'] and j['state']=='complete' and type(j['started']) in [float,int]]
ev=np.mean(evaluations)
fresh=[]
for d in [B/'matched_fresh_predictor_20261206/fits',W/'action_offset_cache14/fresh/fits']:
 for p in sorted(d.glob('*_n8192/complete.json')):
  a=read(p);assert a['steps']==10000 and a['state']=='complete'
  fresh.append(dict(run=p.parent.name,digest=a['schedule_digest'],elapsed=a['elapsed_seconds'],present=all((p.parent/f'predictor_step{k}.pt').exists() for k in [0,100,300,1000,3000,10000])))
write(X/'fresh_inventory.csv',fresh)
assert len(fresh)==18
ff=np.mean([a['elapsed'] for a in fresh])/3600
rows5=[]
for task,count,cells,state in [('SG-1',2,4,'prepared'),('Cross timing',2,4,'requires exact prefix'),('S7 OFF substitution plus sham and control',0,3,'unallocated'),('SG-2',2,4,'conditional'),('small init',2,4,'conditional'),('alpha .25 .5 Cross',2,4,'conditional'),('fresh 6 series',18,0,'conditional'),('Violet',0,4,'prepared after primary'),('second environment',3,6,'unfunded proxy')]:
 time=ff if task.startswith('fresh') else hours
 rows5.append(dict(task=task,fits=count,cells=cells,fit_gpu_h=count*time,eval_gpu_h_proxy=ev*(5 if task.startswith('S7 OFF') else cells),storage_GiB_estimate=count*(1 if task.startswith('fresh') else 5)+cells*.1,opportunity_joint_fits=(count*time+ev*cells)/hours,state=state))
write(X/'budget.csv',rows5)
save(X/'queue_diff.json',dict(applied_gpu_jobs=[],removed=[],changed=[],joint_inventory=57,existing_sg=read(E/'queue.json')['jobs'][:4],proposal=[r['id'] for r in rows(X/'proposals.csv')],boundary='Ready SG deployment after committed replication evaluations, then SG seed 1 before low priority repeats only if new GPU time is authorized. Protect P23, Cycle and sweeps.',estimates=dict(seconds_per_epoch=sg,evaluation_hours=evaluations)))
