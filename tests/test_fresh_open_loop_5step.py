import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec=importlib.util.spec_from_file_location('openloop',Path(__file__).parents[1]/'scripts/fresh_open_loop_5step.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(7)
        self.y=self.rng.normal(size=(32,5,384))
        self.z=self.rng.normal(size=(32,384))

    def test_perfect_and_copy_baselines(self):
        perfect=m.metrics(self.y,self.y,self.z)
        self.assertEqual(perfect['error'].sum(),0)
        self.assertEqual(perfect['response_error'].sum(),0)
        np.testing.assert_allclose(perfect['cosine'],1)
        initial=np.repeat(self.z[:1],32,axis=0)
        copy=np.broadcast_to(initial[:,None],self.y.shape)
        result=m.metrics(copy,self.y,initial)
        np.testing.assert_allclose(result['error'],result['copy'])
        np.testing.assert_allclose(result['response_error'],result['response_true'])
        self.assertTrue(np.isnan(result['cosine']).all())

    def test_common_offset_vs_response_and_scale(self):
        r=m.metrics(self.y+40,self.y,self.z)
        self.assertGreater(r['error'].sum(),0)
        np.testing.assert_allclose(r['response_error'],0,atol=1e-23)
        scaled=m.metrics(2*self.y,self.y,self.z)
        np.testing.assert_allclose(scaled['response_pred'],4*scaled['response_true'])
        np.testing.assert_allclose(scaled['response_error'],scaled['response_true'])
        np.testing.assert_allclose(scaled['cosine'],1)

    def test_degenerate_and_nonfinite(self):
        z=np.zeros_like(self.z);y=np.zeros_like(self.y)
        r=m.metrics(y,y,z)
        self.assertIsNone(m.ratio(r['response_error'].sum(),r['response_true'].sum()))
        self.assertTrue(np.isnan(r['cosine']).all())
        y[0,0,0]=np.nan
        with self.assertRaises(AssertionError):m.metrics(y,y,z)

    def test_ratio_of_sums_not_mean_of_ratios(self):
        base=dict(response_error=2,response_true=4,response_pred=8,count=32,
                  valid_candidates=32,cosine=.5)
        rows=[dict(base,error=1,copy=1),dict(base,error=9,copy=99)]
        out=m.aggregate(rows)
        self.assertAlmostEqual(out['Q'],.1)
        self.assertNotAlmostEqual(out['Q'],(1+9/99)/2)
        self.assertAlmostEqual(out['mse'],10/(64*384))

    def test_autoregression_uses_next_action_and_predicted_proprio(self):
        m.imports()
        import torch
        class Net(torch.nn.Module):
            def forward(self,x):
                y=torch.zeros_like(x)
                # Visual needs prior predicted proprio; proprio needs action.
                y[...,:384]=x[...,384:385]
                y[...,384:394]=x[...,394:404]
                return y
        actions=torch.zeros(2,7,10)
        for j in range(7):actions[:,j]=j+1
        z=torch.zeros(2,3,404);z[:,-1,384:394]=10;z[...,394:404]=actions[:,:3]
        direct=m.rollout(Net(),z,actions,'direct')
        np.testing.assert_allclose(direct[0,:,0].numpy(),[10,3,4,5,6])
        np.testing.assert_allclose(direct[0,:,384].numpy(),[3,4,5,6,7])
        residual=m.rollout(Net(),z,actions,'residual')
        np.testing.assert_allclose(residual[0,:,384].numpy(),[13,17,22,28,35])
        np.testing.assert_allclose(residual[0,:,0].numpy(),[10,23,40,62,90])

class SummaryIntegrationTests(unittest.TestCase):
    def test_clustered_paired_output_and_figures(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td, patch.object(m, 'DEST', Path(td)):
            d=Path(td)
            (d/'features').mkdir();(d/'predictions').mkdir()
            fits=['S7_direct_seed0_n8192','C7_direct_seed0_n8192']
            entries=[dict(id=i,source={'episode':i//2},action_windows=[dict(episode=10,offset=j) for j in range(32)]) for i in range(3)]
            m.save(d/'protocol.json',{'fit_ids':fits})
            m.save(d/'bank_manifest.json',{'starts':entries})
            rng=np.random.default_rng(8)
            for e in entries:
                y=rng.normal(size=(32,5,394)).astype('float32')
                z=np.zeros((32,3,404),dtype='float32')
                for fit in fits:
                    encoder=fit[:2]
                    for color in m.COLORS:
                        factor=(1 if encoder=='S7' else 2)+(color=='redBlock')
                        np.savez_compressed(d/'features'/f"{encoder}_{color}_{e['id']:03d}.npz",y=y,z=z)
                        np.savez_compressed(d/'predictions'/f"{fit}_{color}_{e['id']:03d}.npz",predicted=factor*y)
            m.summarize()
            out=m.read(d/'summaries.json')
            self.assertEqual(out['trajectory_clusters'],2) # Three starts, two clusters.
            self.assertEqual(len(out['metrics']),20)
            for r in out['paired_contrasts']:
                if r['metric']=='R' and r['comparison']=='S7-minus-C7':
                    expected=-1 if r['color']=='default' else -3
                    self.assertAlmostEqual(r['difference'],expected,places=5)
                    self.assertAlmostEqual(r['low'],expected,places=5)
                    self.assertAlmostEqual(r['high'],expected,places=5)
            self.assertTrue((d/'per_candidate.csv.gz').is_file())
            self.assertTrue((d/'curves.pdf').is_file())

if __name__=='__main__':unittest.main()
