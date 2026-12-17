"""Replay a real completed adaptive cell on CPU; all state mutation stays in temporary storage."""
from paths17 import *
import tempfile,copy
import zero17 as z
n=z.n
src=next(j for j in load(old/'manifest.json')['jobs'] if j['key']=='S6_0_default')
j=copy.deepcopy(src);j['state']='running';j.pop('result')
with tempfile.TemporaryDirectory(dir=A17) as d:
 root=Path(d);z.Z=n.ev.Z=root
 real=Z/'eval'/j['id'];p=root/'eval'/j['id'];p.mkdir(parents=True)
 rec=load(real/'verified.json');out=Path(rec['output'])
 (p/out.name).symlink_to(out,target_is_directory=True)
 # Simulate exit after saving targets and complete task outcomes, before verified.json.
 assert z.restore_eval(j) and j['state']=='complete'
 assert j['result']['percent']==rec['percent'] and load(p/'verified.json')['checkpoint']==rec['checkpoint']
 # Simulate exit between verified.json and manifest publication.
 j['state']='running';assert z.restore_eval(j) and j['state']=='complete'
 # Invalid metadata must never be reused.
 v=load(p/'verified.json');v['checkpoint']='mismatch';dump(p/'verified.json',v)
 j['state']='running'
 try:z.restore_eval(j)
 except ValueError:pass
 else:raise AssertionError('stale marker accepted')
 assert j['state']=='running'
 print('PASS real S6 outcome recovery, cached verification and rejection of mismatched checkpoint')
