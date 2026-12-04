import unittest,itertools
import numpy as np
from build import metric
class ResponseChecks(unittest.TestCase):
 def test_constant_action_independent_output(self):
  x=np.array([[1.,2.],[2.,-1.],[-1.,3.]])
  r=metric(x,np.zeros_like(x))
  self.assertEqual(r['response_nse'],1.)
  self.assertEqual(r['amplitude_ratio'],0.)
  self.assertIsNone(r['cosine'])
 def test_common_offsets_cancel(self):
  y=np.array([[1.,2.],[2.,-1.],[-1.,3.]])
  p=y+np.array([13.,-8.])
  for x,z in [(y[1:]-y[0],p[1:]-p[0]),(y-y.mean(0),p-p.mean(0))]:
   r=metric(x,z);self.assertAlmostEqual(r['response_nse'],0.)
   self.assertAlmostEqual(r['cosine'],1.)
 def test_permutation_expectation(self):
  y=np.array([[1.,2.],[2.,-1.],[-1.,3.]]);p=np.array([[2.,1.],[0.,-2.],[3.,1.]])
  y-=y.mean(0);p-=p.mean(0)
  actual=np.mean([metric(y,p[list(order)])['response_nse'] for order in itertools.permutations(range(3))])
  expected=1+np.sum(p*p)/np.sum(y*y)
  self.assertAlmostEqual(actual,expected)
if __name__=='__main__':unittest.main()
