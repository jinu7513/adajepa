"""Explicit CPU integration checks for prepared private oracle-pilot artifacts.

CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python tests/check_oracle_pilot_runtime.py config default A
Use smoke or prefix (arm D) for real checkpoint/simulator integration. These
checks are technical diagnostics, not complete episodes or scientific results.
"""
import contextlib,io,json,os,sys,types
from pathlib import Path
root=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16/oracle_visual_pilot_20261206')
mode,color,arm=sys.argv[1:]
assert mode in ('config','smoke','prefix') and color in ('default','redBlock') and arm in ('A','D')
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
source=(root/'runner.py').read_text()
if mode=='prefix':
 old="if stage=='diagnostic':\n    goal";assert source.count(old)==1
 # Delay only the diagnostic stop; all first-replan oracle scores are unchanged.
 source=source.replace(old,"if stage=='diagnostic' and mpc.iter>=1:\n    goal")
m=types.ModuleType('pilot');m.__file__=str(root/'runner.py');exec(compile(source,m.__file__,'exec'),m.__dict__)
if mode=='config':
 from omegaconf import OmegaConf
 os.environ['ORACLE_CONFIG_ONLY']='1';out=io.StringIO()
 with contextlib.redirect_stdout(out):m.plan_entry(color,arm,'deployment')
 actual=OmegaConf.to_container(OmegaConf.create(out.getvalue()),resolve=True)
 assert actual==m.read(root/'resolved_configs.json')[color+'_'+arm]
else:
 assert arm=='D'
 target=root/'runtime_validation'/(mode+'_'+color)
 assert not target.exists(),'Prior test retained; use a separately reviewed output directory to retry'
 old=m.arguments
 def arguments(c,a,s):return ['hydra.run.dir='+str(target) if x.startswith('hydra.run.dir=') else x for x in old(c,a,s)]
 m.arguments=arguments;m.plan_entry(color,arm,'diagnostic')
 assert m.read(target/'diagnostic_complete.json')['state']=='complete'
 assert m.read(target/'weights_unchanged.json')['state']=='passed'
 if mode=='prefix':
  rows=[json.loads(x) for x in (target/'oracle_calls.jsonl').read_text().splitlines()]
  assert rows and len(rows)>=2
print('PASS',mode,color,arm)
