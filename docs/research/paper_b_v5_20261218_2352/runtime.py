from env5 import *
import platform,importlib.metadata as md
def git(d,*args):return subprocess.check_output(['git','-C',str(d),*args],text=True).strip()
config=[]
for m,i in [('S6',2),('C0',2),('S7-SG',0),('C7-SG',0)]:
 d=directory(m,i)
 import yaml
 a=yaml.safe_load((d/'hydra.yaml').read_text())
 config.append(dict(model=m,expected_seed=i,config=sha(d/'hydra.yaml'),mode=a['model']['forward_mode'],**{k:a['training'].get(k) for k in ['seed','epochs','color_pair_mode','factorial_inverse_weight','factorial_sigreg_weight']}))
save(X/'environment.json',dict(python=platform.python_version(),packages={k:md.version(k) for k in ['numpy','torch','scipy','pygame','hydra-core']},revisions={d.name:git(d,'rev-parse','HEAD') for d in [L,X]},configuration=config,initial_dispatch=(H/'live').read_text().splitlines(),snapshot='prior to first v5 publication'))
