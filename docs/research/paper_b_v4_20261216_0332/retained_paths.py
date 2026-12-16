"""Run balanced diagnostics on sidecar archives after the corresponding workers have finished."""
from base4 import *
name=sys.argv[1]
assert name in ['C7-ref','S7-ref','C7-SG','S7-SG']
exec((F/'paths4.py').read_text().split("if which=='source':")[0],dict_to_use:=dict(__file__=str(F/'paths4.py')))
for p in sorted((K/'retained'/name).glob('*.pth')):
 assert sha(p)==read(p.with_suffix('.json'))['hash']
 state=dict_to_use['torch'].load(p,map_location='cpu',weights_only=False)
 step=int(state['optimizer_steps']);del state
 dict_to_use['run'](name,step,p,False)
