from base import *
import torch,cv2,features as ff
from scripts.robustness_suite import analyse as a
torch.set_grad_enabled(False);torch.set_num_threads(1);cv2.setNumThreads(1)
a.original.encode_trace=a.encode
def run(m,i):
 assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_available()
 frozen0=read(I/'freeze.json');assert sha(I/'inventory.csv')==frozen0['pins'][str(I/'inventory.csv')]
 h=sha(ck(m,i));assert h==read(selection(m,i))['checkpoint_metrics']['5']['sha256']
 c=a.OmegaConf.load(path(m,i)/'hydra.yaml')
 model=a.load_model(ck(m,i),c,int(c.num_action_repeat),torch.device('cpu')).eval()
 assert model.forward_mode==c.model.forward_mode
 tr=a.hydra.utils.instantiate(c.env.dataset.transform)
 for col in ['train',*p.colors]:
  src,key=gate.cache(m,i,col);legacy=src.exists()
  out=store/f'{m}_{i}_{col}.npz';meta=out.with_suffix('.json')
  if meta.exists():
   assert read(meta)['digest']==sha(out) and read(meta)['checkpoint']==h
   continue
  files=sorted(replay.glob(('train' if col=='train' else 'val')+'_*.npz'))
  assert len(files)==(48 if col=='train' else 15)
  for f in files:assert sha(f)==read(gate.T/'protocol.json')['replay_hash'][f.name]
  arr=a.original.extract(model,tr,files[:1] if legacy else files,'default' if col=='train' else col,torch.device('cpu'))
  deviation={}
  if legacy:
   with np.load(src) as b:
    for k in ['z','next_z','predicted_delta','actions','physical_delta','contact','transition','episode']:
     v=b[key+k];ix=b[key+'episode']==arr['episode'][0]
     deviation[k]=float(np.abs(arr[k].astype(float)-v[ix].astype(float)).max())
    arr={k:b[key+k] for k in arr if key+k in b}
   print('delta',deviation)
  pack(out,**{k:v for k,v in arr.items() if k!='phase'})
  save(meta,dict(digest=sha(out),checkpoint=h,source=str(src) if legacy else 'CPU replay',original_hash=sha(src) if legacy else '',deviation=deviation))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
