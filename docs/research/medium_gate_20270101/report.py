from schedule import *
def report():
 test_gate()
 a=get(registration);assert a['pins']==pins()
 decision,summary,records=evidence()
 jobs=a['jobs'];done={j['id'] for j in jobs if state(j)=='complete'};tab=[]
 active=[]
 for j in jobs:
  d=jobdir(j);s=state(j);current=get(d/'status.json') if (d/'status.json').exists() else {}
  if s=='pending':
   if ready(j,done,decision):s='waiting for free GPU'
   elif decision=='hold':s='blocked by result'
   else:s='needs D0 fit' if j['kind']=='eval' else 'needs four passing scores'
  if s in ('claimed','running','starting'):active.append(j['id'])
  tab.append(dict(job=j['id'],state=s,gpu=current.get('gpu',''),start=current.get('started',''),hash=current.get('digest','')))
 write(E/'jobs.csv',tab)
 if records:write(E/'outcomes.csv',records)
 if summary:write(E/'scores.csv',summary)
 lines=['# PointMaze Medium · reproduction status','',f'**Decision: {decision}.** Completed {len(done)}/16 jobs, validated {len(records)}/600 evaluation episodes.','', 'Active jobs: '+(', '.join(active) or 'none in the recorded snapshot')+'.','','[Job states](jobs.csv) · [Plan](PLAN.md) · [Admission record](manifest.json)','']
 if summary:
  lines+=['[Scores](scores.csv) · [Task results](outcomes.csv)','','|Model|Mode|Evaluation seed|Successes|Rate|Decision|','|---|---|---|---|---|---|']
  lines.extend('|{model}|{mode}|{seed}|{count}/{total}|{percent:.2f}%|{decision}|'.format(**r) for r in summary)
 lines+=['','Only epoch 20 Default CEM counts. The four CPU checks use a single replan and are excluded. The user-approved thresholds are 119/150 frozen and 118/150 adaptive on each checkpoint. Training seeds 1 and 2 are excluded.']
 put(E/'STATUS.md','\n'.join(lines)+'\n')
if __name__=='__main__':report()
