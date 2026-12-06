"""CPU integration check: pass one runner stem; requires its prepared private artifacts.
Uses the real Hydra-decorated entrypoint in --cfg mode, never executes a rollout.
Run with CUDA_VISIBLE_DEVICES empty in the corresponding runtime.
"""
import importlib.util,sys,json,io,contextlib
from pathlib import Path
kind=sys.argv[1]
repo=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('entry',repo/'scripts'/f'{kind}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
live=m.b.LIVE if kind=='medium_ood_deployment' else m.LIVE
sys.path.insert(0,str(live));import plan
from omegaconf import OmegaConf
original=plan.main
def cfg_only():
 sys.argv+=['--cfg','job','--resolve'];original()
plan.main=cfg_only
if kind=='matched_fresh_predictor':
 sys.path.insert(0,str(m.DEST/'helpers'))
 expected=json.loads((m.DEST/'resolved_deployment_configs.json').read_text())
 cases=[]
 for cell in m.fits():
  if cell[3]!=8192:continue
  for color in ('default','redBlock'):
   args=m.deployment_arguments(m.DEST/'packages'/m.name(cell),color,m.DEST/'deployment'/m.name(cell)/color)
   cases.append((m.name(cell)+'_'+color,args[1:]))
else:
 p=json.loads((m.DEST/'protocol.json').read_text());expected=json.loads((m.DEST/'resolved_configs.json').read_text());cases=[(c['id'],c['id']) for c in p['cells']]
for key,arg in cases:
 stream=io.StringIO()
 with contextlib.redirect_stdout(stream):
  if kind=='matched_fresh_predictor':sys.argv=arg;m.plan_entry()
  else:m.plan_entry(arg)
 actual=OmegaConf.to_container(OmegaConf.create(stream.getvalue()),resolve=True)
 # Existing prepared scientific configs must be exactly preserved.
 assert actual==expected[key],(key,'resolved config changed')
print('PASS',kind,len(cases),'real decorated entrypoints; identical resolved configs; CUDA disabled')
