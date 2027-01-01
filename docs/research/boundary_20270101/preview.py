from core01 import *
for m,i,s in cells:
 d=folder(m,i,s)
 if not (d/'plan_targets.pkl').exists():continue
 assert visual(pickle.load(open(d/'plan_targets.pkl','rb')))==read(jdir/'registration.json')['tests'][s]['images']
 print(m,i,s,load(d/'.hydra/config.yaml')==cfg(m,i,modes[s]),ev.base.physical_targets(d/'plan_targets.pkl')==phys)
