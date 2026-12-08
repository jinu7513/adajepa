import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from metrics import terms,summarize,match,bootstats

class ContractTests(unittest.TestCase):
 def test_endpoint_reconstruction(self):
  z=np.array([[100.,110.],[120.,130.]])
  d=dict(z=z,next_z=z+2,predicted_delta=np.full_like(z,2),observed_delta=np.full_like(z,2))
  _,_,err,copy,_=terms(d)
  self.assertTrue(np.all(err==0));self.assertTrue(np.all(copy==8))
  self.assertGreater(np.mean((d['predicted_delta']-d['next_z'])**2),100)
 def test_aggregate_ratio_not_mean_ratios(self):
  z=np.zeros((2,1));y=np.array([[1.],[10.]])
  m=summarize(z,y,np.ones(2),np.array([1.,100.]))
  self.assertAlmostEqual(m['Q'],2/101);self.assertNotAlmostEqual(m['Q'],.505)
 def test_window_mismatch_rejected(self):
  a={k:np.arange(3) for k in ('episode','transition','physical_state','physical_delta','actions')};b={k:v.copy() for k,v in a.items()}
  match(a,b);b['transition']=b['transition'][::-1]
  with self.assertRaisesRegex(ValueError,'transition'):match(a,b)
 def test_bootstrap_recomputes_aggregate_ratio(self):
  y=np.array([[1.],[2.],[10.],[11.]]);v=bootstats(y,np.ones(4),np.array([1.,1.,100.,100.]),np.array([0,0,1,1]),np.array([[0,1],[0,0],[1,1]]))
  np.testing.assert_allclose(v['Q'],[2/101,1,.01])
 def test_actual_predict_residual_endpoint_semantics(self):
  # Synthetic constant predictor only; no checkpoint load or model inference.
  import torch
  torch.set_num_threads(2)
  sys.path.insert(0,'/home/jinwoo/adajepa-two-track')
  from models.visual_world_model import VWorldModel
  class Stub:
   concat_dim=1;action_dim=2
   predictor=staticmethod(lambda x:torch.full_like(x,.25))
  obj=Stub();z=torch.arange(36,dtype=torch.float32).reshape(2,3,1,6)
  obj.forward_mode='direct';direct=VWorldModel.predict(obj,z)
  obj.forward_mode='residual';residual=VWorldModel.predict(obj,z)
  torch.testing.assert_close(direct,torch.full_like(z,.25))
  torch.testing.assert_close(residual[...,:-2],z[...,:-2]+.25)
  torch.testing.assert_close(residual[...,-2:],direct[...,-2:])
if __name__=='__main__':unittest.main()
