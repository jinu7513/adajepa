"""Read-only live view, including armed policy before legacy processes relinquish their locks."""
from paths17 import *
from datetime import datetime
from collections import Counter
print(datetime.now().astimezone().isoformat(timespec='seconds'))
for p,h in load(A17/'pins.json').items():assert digest(p)==h,p
assert load(manifest)==load(A17/'joint.json')
jobs=load(manifest)
for gpu in (1,2,0):
 h=load(A17/f'handoff{gpu}.json');p=Path('/proc')/str(h['pid'])
 state=h['stage']
 print('GPU',gpu,state,'pid',h['pid'],p.joinpath('wchan').read_text() if p.exists() else 'not running, inspect log')
 if gpu:
  wp=load(D17/f'gpu{gpu}_status.json')
  print(wp['state'],wp.get('job',''))
  pending=[j['id'].split('seed')[-1] for j in rank17(jobs,gpu) if status(j).get('state') not in ['failed','running','complete']]
  print('preference',pending if '--all' in sys.argv else pending[:6])
  if wp.get('job'):
   run=Path(next(j['completion'] for j in jobs if j['id']==wp['job'])).parent
  else:continue
 else:
  current=[j for path in (N/'manifest.json',V/'review.json') for j in load(path)['jobs'] if j['state']=='running']
  if not current:continue
  j=current[0];print(j['model'],j['kind'],j['seed'])
  if j['kind'] not in ('fit','train'):continue
  run=(Z if j['kind']=='train' else V)/'fits'/j['model']
 f=run/'sampling_progress.jsonl'
 if f.exists():
  with open(f,'rb') as fp:
   fp.seek(max(0,f.stat().st_size-4096))
   print(fp.read().decode(errors='replace').strip().splitlines()[-1][:135])
print('joint',Counter(status(j).get('state','queued') for j in jobs))
print('epoch 5 files',sum(Path(r['path']).exists() for r in load(A17/'verification.json')['inventory']),'/57')
import zero17 as z
print('GPU0 dispatch forecast')
v=z.preview()
for k,a in v.items():print(k,a if '--all' in sys.argv else a[:14])
for q in [jobs,z.n.Q['jobs'],z.r.Q['jobs']]:
 for j in q:
  if j.get('state',status(j).get('state')) in ('blocked','failed'):print('CHECK',j['id'],j.get('result',''))
