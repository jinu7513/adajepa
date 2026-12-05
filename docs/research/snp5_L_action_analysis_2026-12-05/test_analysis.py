import unittest
import numpy as np
from analyze import fidelity,F,P
class Checks(unittest.TestCase):
 def test_zero_action_response_baseline(self):
  x=np.array([[1.,2.],[3.,-1.]])
  out=fidelity(x,np.zeros_like(x))
  self.assertEqual(out['response_nse'],1)
  self.assertIsNone(out['cosine'])
 def test_perfect_relative_response(self):
  y=np.arange(24.).reshape(4,6);p=y+91
  out=fidelity(y[1:]-y[0],p[1:]-p[0])
  self.assertAlmostEqual(out['response_nse'],0)
  self.assertAlmostEqual(out['cosine'],1)
 def test_oracle_and_physical_decomposition(self):
  rng=np.random.default_rng(12);x=rng.normal(size=(32,5));p=rng.normal(size=(32,5));g=np.zeros(5)
  h=F.hybrids(x,p);t=F.cost(x,g)['combined'];self.assertAlmostEqual(F.regret(F.cost(h['D'],g)['combined'],t,5),0)
  dec=P.decompose(x[:,:2],x[:,:2]+4,p[:,:2]);self.assertAlmostEqual(dec['total_mse'],dec['readout_mse']+dec['predictor_increment_mse']+dec['cross_term'])
if __name__=='__main__':unittest.main()
