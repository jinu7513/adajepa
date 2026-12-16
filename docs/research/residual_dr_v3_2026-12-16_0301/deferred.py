"""Print job specifications for future admission. No reservations or execution."""
from v3 import *
import runner,eval15,shlex
def fit(name):
 m=name.split('-')[0];r=next(x.copy() for x in read(B/'manifest.json') if x['id']==m)
 r.update(id=name,output=str(D/'future'/name),epochs=5)
 cmd=runner.command(r);cmd[1:2]=[str(U/'small_train.py'),name]
 return cmd
if __name__=='__main__':
 jobs=[]
 for m in ['C1-small','C5-small','C7-small','C7-small-SG']:
  jobs.append(dict(job=m,GPU_hours=23.2,prerequisite='new approval and exclusive lease, validate resolved config',command=shlex.join(fit(m))))
 for name in ['C7-SG','S7-SG']:
  for c in ['default','redBlock']:
   jobs.append(dict(job=name+'_'+c,GPU_hours=.27,prerequisite='new evaluation approval plus verified checkpoint and lease',command=shlex.join(eval15.base.command(str(V/'fits'/name),c,100,D/'future_eval'/name/c))))
 write('deferred.csv',jobs)
