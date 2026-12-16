from v3 import *
out=[]
def add(job,state,dependency,device,hrs,how,reuse):
 out.append(dict(job=job,status=state,dependency=dependency,device=device,incremental_GPU_hours=hrs,resume=how,reuse=reuse))
for k,p in [('P0','init'),('P1','curves'),('P2','identity'),('P3','adam3'),('P4','actions'),('P5','tracking'),('H5_discovery','deploy3'),('palette','sampler'),('violet','perturb')]:
 add(k,'verified analysis','TRAIN/validation caches and fixed checkpoints','CPU',0,'./cpu '+p+'.py'+(' violet' if k=='violet' else ''),True)
for j in read(W/'joint_queue_20261214/pusht_joint_training_seeds_jobs.json'):
 if j['id'].endswith('_C0'):add(j['id'],'complete' if Path(j['completion']).exists() else 'reserved','joint queue','existing 1/2',0,'joint_queue_20261214/status.py',True)
add('H5_replication','waiting','C0 1,2 Default and Red epoch 5 ON','CPU',0,'./cpu follow_c0.py',True)
for j in read(N/'manifest.json')['jobs']:
 add(j['key'],j['state'],'overnight queue','existing 0',0,'overnight_2026-12-15/MORNING.md',True)
for j in read(V/'review.json')['jobs']:
 if j['kind']=='fit':add(j['model'],j['state'],'overnight release','existing 0',0,'mechanisms_2026-12-15/MORNING.md',True)
for r in rows('deferred.csv'):add(r['job'],'blocked','outside authorized budget','none',r['GPU_hours'],'deferred.csv',False)
add('reverse_cycle','not reserved','second cycle exceeds budget','none',23.2,'sampler only',False)
add('interventional CEM','not reserved','new deployment episodes outside budget','none','NA','fixed bank only',False)
write('status.csv',out)
save(D/'follow_pins.json',{str(p):sha(p) for p in [U/'deploy3.py',U/'PLAN.md',N/'eval15.py',U/'v3.py']})
