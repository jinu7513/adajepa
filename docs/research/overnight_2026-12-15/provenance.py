from common15 import *
import gzip,gate,deploy
with gzip.open(O/'window_ids.csv.gz','rt') as f:
 ids=[r for r in csv.DictReader(f) if r['model']=='D4' and r['color']=='default']
assert len(ids)==270
write('temporal_ids.csv',ids)
pins={}
for m,i in gate.models+[('S0',0)]:
 for c in ['default','redBlock','train']:
  path,k=gate.cache(m,i,c)
  if path.is_file() and str(path) not in pins:pins[str(path)]=sha(path)
 f=W/f'action_offset_cache14/{m}_{i}.npz'
 if f.exists():
  pins[str(f)]=sha(f);assert pins[str(f)]==read(f.parent/'files.json')[str(f)]
save('cohort.json',dict(settings=deploy.base.SETTINGS,commands={c:(deploy.base if c in deploy.base.COLORS else deploy.ood).command(str(folder('S0')),c,100,'OUTPUT') for c in deploy.colors},training=read('resolved.json')['refs'],cache=pins,branch='research/paper-b-predictor-compatible',revision=Path('revision.txt').read_text().strip(),live_revision=subprocess.getoutput('git -C '+str(L)+' rev-parse HEAD'),gpu=subprocess.getoutput('nvidia-smi --query-gpu=index,uuid,memory.total --format=csv'),disk=shutil.disk_usage(Z).free))
save('source_dependencies.json',{str(f):sha(f) for f in [A/'offsets.py',O/'gate.py',R/'candidate_decomposition_2026-12-14/analyze.py',J/'deploy.py',T/'runner.py',deploy.base.DEST/'runner.py',deploy.ood.DEST/'runner.py',L/'scripts/frozen_predictor_study.py',L/'scripts/transition_geometry/counterfactual.py',L/'scripts/robustness_suite/analyse.py']})
