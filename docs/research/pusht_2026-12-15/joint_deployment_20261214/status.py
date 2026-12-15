import json,time
from pathlib import Path
q=Path(__file__).resolve().parent
cur=json.loads((q/'current.json').read_text())
s=json.loads((q/'progress.json').read_text())
print(f"Evaluation seed 100. Validated {s['complete']}/{s['total']} new cells, {s['validated_new_tasks']}/{50*s['total']} new tasks")
for t in cur.get('slots',{}).values():
 live=Path(f"/proc/{t['pid']}").exists()
 print(t['job']['id'],'running' if live else 'check worker',round((time.time()-t['started'])/60,1),'min')
 log=Path(t['output'])/'logs.json' if 'output' in t else None
 if log and log.exists():
  count=0
  for line in log.read_text().splitlines():
   try:r=json.loads(line)
   except ValueError:continue
   if 'mpc/success_rate' in r and r['step']==1:count+=1
  print('Tasks started with MPC logs:',count)
print(q/'summary.csv')
