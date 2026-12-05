import unittest
import numpy as np
from build import hybrids,cost,pairwise_parts,elite,regret
class OracleTests(unittest.TestCase):
 def test_perfect_response_wrong_anchor_can_reverse_ranking(self):
  x=np.zeros((3,5));x[:,0]=[0,1,2];g=np.array([1.,0,0,0,0]);p=x.copy();p[:,0]+=10
  h=hybrids(x,p);s={k:cost(v,g)['agent'] for k,v in h.items()};t=s['D']
  self.assertGreater(regret(s['A'],t,1),0)
  self.assertAlmostEqual(regret(s['B'],t,1),0)
  np.testing.assert_allclose(s['A'],s['C'])
 def test_factorial_pair_identity(self):
  rng=np.random.default_rng(7);x=rng.normal(size=(32,5));p=rng.normal(size=(32,5));g=rng.normal(size=5)
  h=hybrids(x,p)
  for obj in ['agent','block_xy','block_pose','combined']:
   scores={k:cost(v,g)[obj] for k,v in h.items()};r=pairwise_parts(scores,scores['D'])
   self.assertAlmostEqual(r['predicted_gap']-r['true_gap'],r['anchor_contribution']+r['response_contribution']+r['interaction_contribution'])
 def test_oracle_both_and_ties(self):
  x=np.zeros((32,5));x[:,0]=np.arange(32)%4;g=np.zeros(5);p=x+3
  h=hybrids(x,p);t=cost(x,g)['agent'];self.assertAlmostEqual(regret(cost(h['D'],g)['agent'],t,5),0)
  w=elite(np.zeros(32),5);np.testing.assert_allclose(w,np.ones(32)/32)
 def test_angle_recomposition(self):
  x=np.zeros((3,5));p=x.copy();x[:,4]=np.deg2rad([179,-179,175]);p[:,4]=np.deg2rad([-170,170,160]);h=hybrids(x,p)
  np.testing.assert_allclose(cost(h['A'],np.zeros(5))['block_pose'],cost(p,np.zeros(5))['block_pose'])
if __name__=='__main__':unittest.main()
