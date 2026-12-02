import unittest,json
from pathlib import Path
import numpy as np
from calibration_analysis import fit,predict,ridge_grid,rigid,distances,angle_distances,ALPHAS
R=Path(__file__).resolve().parent
class DiagnosticTests(unittest.TestCase):
 def test_known_orthogonal_and_translation(self):
  rng=np.random.default_rng(9);x=rng.normal(size=(40,8));q=np.linalg.qr(rng.normal(size=(8,8)))[0];y=x@q+3;xm,ym,r,rank=rigid(x,y);self.assertEqual(rank,8);np.testing.assert_allclose((x-xm)@r+ym,y,atol=1e-10)
 def test_underdetermined_rank_is_disclosed(self):
  rng=np.random.default_rng(4);x=rng.normal(size=(6,12));q=np.linalg.qr(rng.normal(size=(12,12)))[0];xm,ym,r,rank=rigid(x,x@q+2);self.assertLessEqual(rank,5);np.testing.assert_allclose((x-xm)@r+ym,x@q+2,atol=1e-9)
 def test_ridge_grid_matches_individual_fits(self):
  rng=np.random.default_rng(5);x=rng.normal(size=(20,30));y=rng.normal(size=(20,4));v=rng.normal(size=(7,30));grid=ridge_grid(x,y,v)
  for i,a in enumerate(ALPHAS):np.testing.assert_allclose(grid[i],predict(v,fit(x,y,a)),atol=1e-7,rtol=1e-7)
 def test_pairwise_rigid_invariance(self):
  rng=np.random.default_rng(3);x=rng.normal(size=(20,8));q=np.linalg.qr(rng.normal(size=(8,8)))[0];np.testing.assert_allclose(distances(x),distances(x@q+8),atol=1e-10)
 def test_wrapped_pairwise_angles(self):
  a=angle_distances(np.array([np.pi-.1,-np.pi+.1,0.]));self.assertEqual(a.shape,(3,3));self.assertAlmostEqual(a[0,1],.2);np.testing.assert_allclose(a.diagonal(),0);np.testing.assert_allclose(a,a.T)
 def test_nested_trajectory_separation(self):
  m=json.loads((R/'calibration_manifest.json').read_text())
  for model,v in m['folds'].items():
   seen=[]
   for f in v['outer']:
    cal=set(f['calibration_trajectories']);test=set(f['test_trajectories']);self.assertFalse(cal&test);self.assertEqual(len(cal),14);self.assertEqual(len(test),7);seen+=list(test)
    self.assertEqual(set(sum(f['inner_validation_trajectories'],[])),cal)
   self.assertEqual(sorted(seen),list(range(21)))
 def test_original_readout_parity(self):
  import pandas as pd
  self.assertLess(pd.read_csv(R/'reused_probe_parity.csv').absolute_difference.max(),.002)
 def test_native_selection_parity(self):
  m=json.loads((R/'cached_diagnostics_manifest.json').read_text());self.assertLess(m['native_primary_regret_parity_max_abs'],1e-4)
if __name__=='__main__':unittest.main()
