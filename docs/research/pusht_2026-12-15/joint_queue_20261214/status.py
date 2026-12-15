from pathlib import Path
from collections import Counter
import json,re,os,sys
q=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text()) if p.exists() else {}
counts=Counter()
for j in read(q/'pusht_joint_training_seeds_jobs.json'):
 s=read(q/'jobs'/j['id']/'status.json')
 d=Path(j['completion']).parent
 state=s.get('state','queued')
 text=''
 if state=='running':
  if any(not Path(f'/proc/{s[k]}').exists() for k in ('pid','child_pid') if k in s):state='check worker'
  if (d/'train.log').exists():
   with (d/'train.log').open('rb') as f:
    f.seek(max(0,(d/'train.log').stat().st_size-8192))
    text=f.read().decode(errors='replace').strip().splitlines()
    text=text[-1][-120:] if text else 'starting'
 if state=='complete' and read(Path(j['completion'])).get('state')!='complete':state='check output'
 counts[state]+=1
 if state not in ('queued','complete') or '--all' in sys.argv:print(state,j['id'],'GPU',s.get('gpu','-'),text)
print(dict(counts))
