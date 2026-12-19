from shared import *
import features as f
f.folder=run
f.cp=ck
f.Z=E
f.torch.set_num_threads(4)
f.gate.cache=lambda *args:(E/'unused',None)
for m in (sys.argv[1:] or models):
 if ready(m):
  f.encode(m,0,'cpu')
