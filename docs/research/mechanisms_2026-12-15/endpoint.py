from local15 import *
import features as f,diagnostics as dg,torch
def evaluate(m,new=False):
 d=V/'fits'/m if new else folder(m)
 for e in (5,3):
  p=d/f'checkpoints/model_{e}.pth'
  if not p.exists():continue
  report=Y/f'geometry_{m}_{e}.csv'
  if report.exists() and rows(report)[0]['checkpoint']==sha(p):continue
  cfg=f.a.OmegaConf.load(d/'hydra.yaml')
  model=f.a.load_model(p,cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval()
  write(report,[dict(model=m,epoch=e,checkpoint=sha(p),**dg.geometry(model)[2])])
  del model
 if new:
  f.cp=lambda m,i:d/'checkpoints/model_5.pth'
  f.folder=lambda m,i:d
  f.Z=V
  f.encode(m,0,'cuda' if os.getenv('CUDA_VISIBLE_DEVICES') else 'cpu')
  g={}
  exec((N/'mechanism.py').read_text().split('\nfor m,i in gate.models')[0],g)
  g.update(Z=V,cp=f.cp)
  ep,tr,t=g['val'](m,0);g['eps']=np.unique(ep)
  assert np.array_equal(ep,np.repeat(g['eps'],18)) and tr.shape==(864,384)
  r2=sq(ctr(tr.astype(float))).mean();key=dict(model=m,seed=0,mode='joint')
  g['measure'](key,t.reshape(2,3,15,18,384),r2)
  x,y=g['candidates'](m,0,'joint');g['measure'](key,x,r2,y)
  assert len(g['stats'])==2
  write(Y/f'endpoint_{m}.csv',g['stats']);write(Y/f'clusters_{m}.csv',g['raw'])
if __name__=='__main__':
 for m in sys.argv[1:] or ['S7','C7','P25','P50','P75']:evaluate(m,m in read('fit_specs.json'))
