from common import *
import platform,importlib.metadata as md
assert not (out/'provenance.json').exists()
lockplan();r=frozen()
assert not any(root(*a).exists() for a in matrix)
assert len(train)==48 and set(parents).isdisjoint(int(np.load(t)['episode']) for t in train)
files=[X/t for t in ['PLAN_V5.md','freeze.json','colors.csv','color_paired.csv','panel.py','render.py','physical5.py','decision.py','decision_candidates.csv','bank.json','panel_audit.csv']]+[M/t for t in ['starts.csv','runs.csv','contrasts.csv','REFERENCE.md','gate27.py','reservations.csv']]+[F/'cache4.py',F/'scenes.py',L/'planning/objectives.py',L/'scripts/transition_geometry/counterfactual.py',bank/'contract.json',bank/'manifest.json',manifest,deploy/'references.csv',*train,*[v/'PLAN.md' for v in pilots.values()],R/'pointmaze_replication_20261228_0235/color_review/colors.csv']
pins={str(t):sha(t) for t in files}
for m,i in fits:
 f=cp(m,i);pins[str(f)]=sha(f);assert pins[str(f)]==refs[m,i,'redBlock']['checkpoint']
 pins[str(path(m,i)/'hydra.yaml')]=sha(path(m,i)/'hydra.yaml')
 for j in range(15):
  t=panel(m,i,j);z=read(t.with_suffix('.json'));pins[str(t)]=sha(t)
  assert pins[str(t)]==z['hash'] and z['checkpoint']==pins[str(f)] and z['scene']==read(H/f'scene{j}.json')['hash']
order=[]
for j in range(15):
 t=bf(j);pins[str(t)]=sha(t);assert pins[str(t)]==read(X/'bank.json')[t.name]
 s=H/f'scene{j}.npz';pins[str(s)]=sha(s);assert pins[str(s)]==read(s.with_suffix('.json'))['hash']
 b=banks(j);assert len(np.unique(b['actions'],axis=0))==32
 order.append(dict(start=j,parent=parents[j],candidates=arrhash(b['actions']),contact=arrhash(b['contact'])))
save(out/'provenance.json',dict(time=stamp(),revision=git(out,'rev-parse','HEAD'),branch=git(out,'branch','--show-current'),runtime=git(L,'rev-parse','HEAD'),versions={k:md.version(k) for k in ['numpy','torch','scipy','pygame','pymunk']},python=platform.python_version(),precision='CPU FP32 frozen panel, float64 analyses',plan=sha(out/'PLAN.md'),known=(out/'PLAN.md').read_text().splitlines()[1],queue=sha(queue),bank=read(bank/'contract.json')['version'],order=order,conditions=C,panel_indices=ids,task_order=r['tasks'],physical=r['physical'],pins=pins))
put(out/'lock.sha256',sha(out/'provenance.json')+'\n')
for f in ['PLAN.md','provenance.json','lock.sha256']:(out/f).chmod(0o444)
