from base import *
from inventory01 import status
import shlex,traceback
p.preflight();frozen()
jobs=[];raw=[];miss=[];errs=[]
assert len(ev.tasks)==50 and len(set(ev.episodes))==48 and ident(ev.tasks)==read(I/'freeze.json')['tasks']
for m,i in cases0:
 for c in p.colors:
  d=dest(m,i,c);key=dict(model=m,seed=i,color=c);job=O/f'jobs/{m}_{i}_{c}'
  if (m,i,c) not in refs and not (job/'done.json').exists():
   miss.append(dict(**key,state=status(m,i,c),cmd='cd '+str(L)+' && '+shlex.join(ev.base.command(str(path(m,i)),c,100,job))))
   continue
  try:
   assert read(selection(m,i))['selected_epoch']==5
   h=read(selection(m,i))['checkpoint_metrics']['5']['sha256']
   if (m,i,c) in refs:
    tag=refs[m,i,c]
    assert h==tag['checkpoint'] and sha(d/'.hydra/config.yaml')==tag['config']
   else:
    assert read(job/'job.json')['checkpoint']==h==read(job/'done.json')['result']['checkpoint']
    assert read(job/'job.json')['cmd']==ev.base.command(str(path(m,i)),c,100,job)
    refs[m,i,c]=dict(checkpoint=h)
   import run36
   run36.refs=dict(refs);run36.refs[m,i,'redBlock']=dict(checkpoint=h)
   rec=record((m,i,c),d,True)
   if d==job:assert [int(t['success']) for t in rows(job/'tasks.csv')]==[r['success'] for r in rec]
   else:assert np.isclose(sum(t['success'] for t in rec)*2,float(tag['percent']))
   assert len(rec)==50 and all(t['checkpoint']==h and t['success'] in [0,1] for t in rec)
   jobs.append(dict(**key,path=str(d),checkpoint=h,config=sha(d/'.hydra/config.yaml'),target_file=sha(d/'plan_targets.pkl'),physical=phys,images=ident(read(home/'images.json')[rec[0]['color']]),logs=sha(d/'per_iter_logs.json'),success=sum(t['success'] for t in rec)))
   raw.extend(rec)
  except Exception:
   errs.append(dict(**key,error=traceback.format_exc()));print(m,i,c,errs[-1]['error'])
 print('verified',m,i)
if miss:write(I/'pending_deployment.csv',miss)
else:put(I/'pending_deployment.csv','model,seed,color,state,cmd\n')
save(store/'deploy_errors.json',errs)
assert not errs
write(I/'tasks.csv',raw);write(I/'deployment.csv',jobs)
