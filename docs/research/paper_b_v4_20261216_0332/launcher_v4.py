"""Versioned entry point. Does not acquire a device or modify the existing worker."""
from base4 import *
import instrument as obs4
m=sys.argv[1]
job=read(Y/'fit_specs.json')[m]
assert m in ['C7-ref','S7-ref','C7-SG','S7-SG']
assert sha(Y/'train_follow.py')==read(V/'review.json')['pins'][str(Y/'train_follow.py')]
if '--cfg' not in sys.argv:
 assert os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1'
 assert sys.argv[2:]==job['command'][3:] and read(F/'instrument_test.json')['passed']
 assert sha(F/'instrument.py')==read(F/'instrument_test.json')['observer']
src=(Y/'train_follow.py').read_text()
a='            if net._capture_source:\n                record=dg.before'
b='            if record is not None:\n                rr=dg.after'
assert src.count(a)==src.count(b)==1
src=src.replace(a,"            obs4.capture(self,net,m,'before',loss_components,obs,act)\n"+a).replace(b,"            obs4.capture(self,net,m,'after',loss_components,obs,act)\n"+b)
exec(compile(src,str(Y/'train_follow.py'),'exec'),globals())
