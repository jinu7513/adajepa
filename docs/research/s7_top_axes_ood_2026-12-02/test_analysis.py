import unittest,json
from pathlib import Path
import numpy as np,pandas as pd
R=Path(__file__).resolve().parent
class Tests(unittest.TestCase):
 def test_original_probe_parity(self):
  a=pd.read_csv(R/'original_probe_parity.csv');self.assertEqual(len(a),130);self.assertLess(a.absolute_difference.max(),1e-5)
 def test_all_curve_cells_present(self):
  a=pd.read_csv(R/'readout_curves.csv');self.assertEqual(len(a),455);self.assertFalse(a.duplicated(['condition','mode','target','band','k']).any());self.assertTrue(np.isfinite(a.euclidean_rmse).all())
  for c in a.condition.unique():
   for mode,target in [('observed','block_xy'),('observed','block_displacement'),('observed','action'),('predicted','block_displacement')]:
    x=a[(a.condition==c)&(a['mode']==mode)&(a.target==target)&a.band.isin(['head','full'])];self.assertEqual(sorted(x.k.tolist()),[4,8,16,32,64,128,384])
 def test_real_L_and_paired_T_controls(self):
  a=np.load(R/'default_features_private.npz')
  for c in ['redBlock','snp1','snp5']:
   b=np.load(R/f'{c}_features_private.npz')
   for key in ['episode','transition','actions','physical_state','physical_delta','contact']:np.testing.assert_array_equal(a[key],b[key])
  b=np.load(R/'L_features_private.npz');np.testing.assert_array_equal(a['actions'],b['actions']);self.assertFalse(np.array_equal(a['physical_state'],b['physical_state']))
 def test_band_energy_conservation_and_ratio_identity(self):
  a=pd.read_csv(R/'band_dynamics.csv')
  for c in a.condition.unique():
   f=a[(a.condition==c)&(a.band=='full')].iloc[0]
   for k in [4,8,16,32,64,128]:
    h=a[(a.condition==c)&(a.band=='head')&(a.k==k)].iloc[0];t=a[(a.condition==c)&(a.band=='tail')&(a.k==k)].iloc[0]
    for key in ['observed_transition_energy_fraction','prediction_error_energy_fraction','centered_on_train_state_energy_fraction']:self.assertAlmostEqual(h[key]+t[key],1.,places=10)
    self.assertAlmostEqual(h.prediction_over_copy*h.observed_transition_energy_fraction+t.prediction_over_copy*t.observed_transition_energy_fraction,f.prediction_over_copy,places=10)
 def test_train_only_hyperparameters_unchanged(self):
  m=json.loads((R/'analysis_manifest.json').read_text());old=pd.read_csv(R.parent/'head_tail_tradeoff_20261202/probe_hyperparameters.csv');old=old[old.model=='S7'];new=pd.DataFrame(m['readout_hyperparameters']);pd.testing.assert_frame_equal(old.reset_index(drop=True),new[old.columns].reset_index(drop=True),check_dtype=False)
 def test_trajectory_aggregation_recovers_report(self):
  a=pd.read_csv(R/'per_trajectory_errors.csv.gz');a=a[a.stratum=='all'];b=pd.read_csv(R/'readout_curves.csv').set_index(['condition','mode','target','band','k'])
  for key,g in a.groupby(['condition','mode','target','band','k']):
   self.assertEqual(g.trajectory.nunique(),15);self.assertEqual(g.n.sum(),270);self.assertAlmostEqual(np.sqrt(g.coordinate_squared_error_sum.sum()/g.n.sum()*g.target_dimensions.iloc[0]),b.loc[key].euclidean_rmse,places=9)
if __name__=='__main__':unittest.main()
