from common27 import *
import features as f
lockplan()
f.folder=path;f.cp=lambda m,i:path(m,i)/'checkpoints/model_5.pth';f.Z=O;f.gate.cache=lambda *args:(O/'unused',None)
for m in ['S7','C7']:
 f.encode(m,1,'cuda')
