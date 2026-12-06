import unittest
import numpy as np
from analyze import cov,spectrum,partition,ridge
class RankTests(unittest.TestCase):
 def test_local_rank_is_not_pooled_rank(self):
  # Two histories: one action axis each, but different axes across histories.
  z=np.array([[[-1.,0],[1,0]],[[0,-1],[0,1]]])
  self.assertTrue(all(abs(spectrum(cov(x))[0]-1)<1e-10 for x in z))
  self.assertAlmostEqual(spectrum(cov(z.reshape(-1,2)))[0],2)
 def test_common_history_offsets_do_not_change_action_covariance(self):
  rng=np.random.default_rng(4);z=rng.normal(size=(5,8,7));shift=rng.normal(size=(5,1,7))*10
  def within(a):
   b=a-a.mean(1,keepdims=True);return b.reshape(-1,7).T@b.reshape(-1,7)/40
  self.assertTrue(np.allclose(within(z),within(z+shift)))
  self.assertFalse(np.allclose(cov(z.reshape(-1,7)),cov((z+shift).reshape(-1,7))))
 def test_paired_appearance_decomposition(self):
  state=np.array([[-1.,0],[1,0]]);z=np.stack([state+[0,-2],state+[0,2]])
  r=partition(z);self.assertAlmostEqual(r['appearance_fraction'],.8)
  r=partition(np.stack([state,state]));self.assertAlmostEqual(r['appearance_fraction'],0)
 def test_full_ridge_invariant_to_orthogonal_rotation(self):
  rng=np.random.default_rng(9);x=rng.normal(size=(80,6));y=x[:,:2];q=np.linalg.qr(rng.normal(size=(6,6)))[0]
  a=ridge(x,y);b=ridge(x@q,y);self.assertTrue(np.allclose(a(x),b(x@q)))
if __name__=='__main__':unittest.main()
