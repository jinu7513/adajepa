from core02 import *
import yaml
for c in paints:
 env=dict(p.n.env,PYTHONPATH=str(L)+':'+p.n.env.get('PYTHONPATH',''),MODE02=c,CUDA_VISIBLE_DEVICES='',SDL_VIDEODRIVER='dummy')
 out=subprocess.check_output(custom('S7',0,c)+['--cfg','job'],cwd=L,env=env,text=True)
 actual=yaml.safe_load(out);expected=config('S7',0,c)
 assert actual==expected,[k for k in actual if actual[k]!=expected.get(k)]
 print(c,'hydra OK')
