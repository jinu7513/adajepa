import unittest
import numpy as np
from analyze import weighted_score,choose,stats,elite_weights
from probes import basis,ridge_grid,ALPHAS,project
class Checks(unittest.TestCase):
 def test_anchor_and_calibration(self):
  t=np.array([1.,2.,5.]);q=np.array([2.,4.,1.]);p=np.array([.1,.3,.2])
  for way in ['raw_native','calibrated_native']:
   score,_=weighted_score(t,q,p,.5,t.mean(),q.mean(),way);np.testing.assert_allclose(score,t+q+p)
  for a in np.arange(9)/8:
   score,_=weighted_score(t,q,p,a,t.mean(),q.mean(),'calibrated_native');self.assertAlmostEqual((score-p).mean(),(t+q).mean())
 def test_selection_excludes_test(self):
  loss=np.array([[3.,4.,1.],[2.,1.,10.] ]);configs=[(0,2,.5),(1,0,.25)];fit=np.array([0,1]);before=choose(loss,configs,fit);loss[:,2]=[-1e20,1e20];self.assertEqual(before,choose(loss,configs,fit))
 def test_tied_elites(self):
  np.testing.assert_allclose(elite_weights(np.ones(32),5),np.ones(32)/32)
  w=elite_weights(np.array([0,1,1,1,3]),2);np.testing.assert_allclose(w,[.5,1/6,1/6,1/6,0])
 def test_complete_tail_decomposition(self):
  rng=np.random.default_rng(42);z=rng.normal(size=(12,32));u,_=basis(z);x=rng.normal(size=(7,32))
  np.testing.assert_allclose(u@u.T,np.eye(32),atol=1e-12)
  for k in [4,8,16]:np.testing.assert_allclose(np.sum(project(x,u,'head',k)**2,1)+np.sum(project(x,u,'tail',k)**2,1),np.sum(x*x,1),atol=1e-10)
 def test_ridge_dual_primal_parity(self):
  rng=np.random.default_rng(6);x=rng.normal(size=(24,38));y=rng.normal(size=(24,3));v=rng.normal(size=(9,38));scale=np.sqrt(np.mean(np.var(x,0)));pred=ridge_grid(x,y,v,scale);xm=x.mean(0);ym=y.mean(0);ys=y.std(0);z=(x-xm)/scale
  for i,a in enumerate(ALPHAS):
   w=np.linalg.solve(z.T@z+a*np.eye(38),z.T@((y-ym)/ys));p=(v-xm)/scale@w*ys+ym;np.testing.assert_allclose(pred[i],p,rtol=1e-8,atol=1e-8)
 def test_uniform_control_axis(self):
  x=np.zeros((7,2,2,15,5));rng=np.random.default_rng(4);x[:]=rng.normal(size=x.shape);fit=np.arange(10);np.testing.assert_allclose(x[:,0,0,fit,0].mean(1),x[:,0,0,:,0][:,fit].mean(1))
if __name__=='__main__':unittest.main()
