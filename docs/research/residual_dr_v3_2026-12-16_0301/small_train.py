"""Proposed training entry point. Existing queues do not invoke this file."""
from v3 import *
import torch,skip
from deferred import fit
name=sys.argv[1];assert name in ['C1-small','C5-small','C7-small','C7-small-SG']
cfg='--cfg' in sys.argv
if not cfg:
 assert os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')=='GPU-9ab701a1-91b6-1a8d-5a27-b17d2ec5962e'
 assert sys.argv[2:]==fit(name)[3:]
skip.install(name.endswith('-SG'))
def change(model):
 p=model.transformer.norm
 assert p.weight.shape==(404,)
 with torch.no_grad():
  p.weight[:384].normal_(0,1e-3,generator=torch.Generator(device=p.weight.device).manual_seed(16))
  p.bias[:384].zero_()
src=(L/'train.py').read_text()
a='            source_predictor = source["predictor"]'
assert src.count(a)==1
src=src.replace(a,a+'\n            change(source_predictor)')
sys.path[:]=[str(L)]+[s for s in sys.path if s not in list(map(str,[J,T,A,O,L]))]
os.chdir(L);__file__=str(L/'train.py');sys.argv=[__file__]+sys.argv[2:]
exec(compile(src,__file__,'exec'),globals())
