import unittest
import numpy as np
from analyze import metrics
class MetricsTests(unittest.TestCase):
 def setUp(self):
  self.r=np.random.default_rng(42);self.y=self.r.normal(size=(32,384));self.g=np.zeros((32,384))
 def test_perfect(self):
  d=metrics(self.y,self.y,self.g,384)
  self.assertAlmostEqual(d['cosine'],1);self.assertAlmostEqual(d['variance_ratio'],1);self.assertAlmostEqual(d['endpoint_nse'],0)
 def test_common_shift_hidden_by_variance(self):
  bias=self.r.normal(size=384);d=metrics(self.y+bias,self.y,self.g,384)
  self.assertAlmostEqual(d['variance_ratio'],1);self.assertAlmostEqual(d['cosine'],1);self.assertAlmostEqual(d['response_nse'],0);self.assertGreater(d['centroid_nse'],0);self.assertGreater(d['goal_centered_cost_nrmse'],0)
 def test_double_gain(self):
  mu=self.y.mean(0);d=metrics(mu+2*(self.y-mu),self.y,self.g,384)
  self.assertAlmostEqual(d['cosine'],1);self.assertAlmostEqual(d['amplitude_ratio'],2);self.assertAlmostEqual(d['variance_ratio'],4);self.assertAlmostEqual(d['paired_magnitude_nse'],1);self.assertAlmostEqual(d['direction_nse'],0)
 def test_permutation_preserves_distribution_not_actions(self):
  d=metrics(self.y[::-1],self.y,self.g,384)
  self.assertAlmostEqual(d['variance_ratio'],1);self.assertAlmostEqual(d['covariance_relative_frobenius'],0);self.assertGreater(d['response_nse'],.1);self.assertLess(d['cosine'],.5)
if __name__=='__main__':unittest.main()
