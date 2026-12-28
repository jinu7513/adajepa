from common27 import *
import subprocess
lockplan()
early=[]
for x in 'SC':
 for step in [0,100,300]:
  a,b=[read(K/'observations'/(x+'7'+y)/f'{step}.json') for y in ('-ref','-SG')]
  tests={k:a[k]==b[k] for k in ['rng','gpu_rng','history','target','proprio_hash','action_hash','probe','weights']}
  assert all(v for k,v in tests.items() if k!='weights' or step==0)
  early.append(dict(family=x,step=step,**tests))
write(M/'matched.csv',early)
s=[]
for r in rows(M/'manifest.csv'):
 if r['bank']!='V5x15x32' or not r['checkpoint']:continue
 m=r['model'];i=int(r['seed']);d=path(m,i)
 a=d/'data_sampling_audit.json';p=d/'appearance_pairs_epoch_5.json'
 if not a.exists() or not p.exists():continue
 z=read(a);q=read(p)['pair_counts'];same=sum(v for k,v in q.items() if k.split('->')[0]==k.split('->')[1])
 if m[0]=='S':assert same==sum(q.values())
 if m[0]=='C' and m!='Cycle':assert not same
 assert z['batch_size']==32 and z['window_count']==1981721 and z['optimizer_steps_per_complete_epoch']==61929
 s.append(dict(model=m,seed=i,ratio=same/sum(q.values()),windows=z['window_count'],steps=z['optimizer_steps_per_complete_epoch'],lengths=ident(z['source_episode_lengths']),counts=ident(q),**q))
write(M/'sampling.csv',s)
pilot=O/'engineering/994'
assert all(read(pilot/k/'valid.json')['passed'] for k in ['native','sham','replacement'])
for k in ['trace','execution']:assert sha(pilot/'native'/(k+'.json'))==sha(pilot/'sham'/(k+'.json'))
save(M/'engineering.json',dict(benchmark=False,seed=994,source=102,device='cpu',iterations=2,replans=2,candidates=8,sham_exact=True,updates=0,renderer=read(M/'render_check.json'),rank_positions_changed=[x['difference'] for x in read(pilot/'replacement/trace.json')],trace=sha(pilot/'native/trace.json'),execution=sha(pilot/'native/execution.json')))
jobs=read(O/'queue.json')
seen=set();status=[]
for job in jobs+read(O/'handover.json'):
 name=job['id'];root=O/'jobs'/name
 if name in seen:continue
 seen.add(name)
 state=next((k for k in ('done','failed','active') if (root/(k+'.json')).exists()),'reserved' if job in jobs else 'handover')
 status.append(dict(id=name,status=state,prior_error=(root/'failed.json').exists(),result=read(root/'done.json')['result'].get('count') if state=='done' else None))
write(M/'jobs.csv',status)
assert len([j for j in jobs if j['kind']=='fit'])<=8
g=M/'block2_preflight.json'
if not g.exists():save(g,dict(passed=False,expected=153600,observed=0,reason='Awaiting full bank validation',pins={},dry=False))
test=read(g)
if test['passed']:
 from gate27 import verify
 verify()
def pinned(p):return subprocess.check_output(['git','show','c7b3bc3:docs/research/'+X.name+'/'+p],cwd=M)
for name in ['PLAN_V5.md','colors.csv']:
 assert pinned(name)==(X/name).read_bytes()
s=rows(M/'manifest.csv')
save(M/'validation.json',dict(freeze=sha(M/'PLAN.md'),anchors=read(M/'audit.json'),skip_retest=read(M/'skip_test.json'),V5_at_c7b3bc3=True,panel_counts=len({(r['model'],r['seed']) for r in rows(M/'runs.csv') if r['color']=='panel'}),raw_tasks=len(rows(M/'tasks.csv')),h1_starts=len(rows(M/'starts.csv')),bank_passed=test['passed'],p2=read(M/'p2_design.json')['design'],sham='short CPU engineering only',controls='ON seed 1 early minibatch archives unavailable',sha={f.name:sha(f) for f in sorted(M.glob('*.csv'))}))
