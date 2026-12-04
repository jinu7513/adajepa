import unittest
import numpy as np
from build import decompose,regret,wrap
class PhysicalChecks(unittest.TestCase):
 def test_signed_cancellation(self):
  t=np.array([[1.,0.],[0.,1.]])
  a=t+2;p=t+1
  r=decompose(t,a,p)
  self.assertLess(r['cross_term'],0)
  self.assertLess(r['total_mse'],r['readout_mse'])
  self.assertAlmostEqual(r['total_mse'],r['readout_mse']+r['predictor_increment_mse']+r['cross_term'])
 def test_ties_uniform(self):
  t=np.array([0.,2.,4.,6.]);c=np.zeros(4)
  self.assertAlmostEqual(regret(c,t,1),3.)
  self.assertAlmostEqual(regret(c,t,2),2.)
  self.assertAlmostEqual(regret(t,t,2),0.)
 def test_wrapped_angle(self):
  self.assertAlmostEqual(float(wrap(np.deg2rad(179)-np.deg2rad(-179))),np.deg2rad(-2))
 def test_relative_offset_cancels(self):
  y=np.array([[3.,4.],[6.,9.],[1.,2.]])
  z=y+123.
  np.testing.assert_allclose(y[1:]-y[0],z[1:]-z[0])
if __name__=='__main__':unittest.main()
