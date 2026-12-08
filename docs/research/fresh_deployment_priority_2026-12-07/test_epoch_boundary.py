import sys,tempfile,unittest,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'scripts'))
from epoch_boundary_deployment_priority import atomic_boundary,validate_payload,matching_process
class SafetyTests(unittest.TestCase):
 def test_only_atomic_full_checkpoint_pair(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'checkpoints';p.mkdir();(p/'model_3.pth').write_bytes(b'complete')
   (p/'model_latest.pth').write_bytes(b'partial')
   self.assertFalse(atomic_boundary(d,3));(p/'model_latest.pth').unlink();os.link(p/'model_3.pth',p/'model_latest.pth')
   self.assertTrue(atomic_boundary(d,3));self.assertFalse(atomic_boundary(d,4))
 def test_partial_rejected(self):
  with self.assertRaisesRegex(ValueError,'completed'):validate_payload(dict(epoch=3,partial_batch=100),3)
 def test_missing_rng_rejected(self):
  p={k:{} for k in ('encoder','predictor','action_encoder','proprio_encoder','encoder_optimizer','predictor_optimizer','action_encoder_optimizer')};p.update(epoch=3,partial_batch=None,optimizer_steps=100)
  with self.assertRaisesRegex(ValueError,'rng_state'):validate_payload(p,3)
  p['rng_state']={};validate_payload(p,3)
 def test_wrong_process_identity_never_matches(self):
  self.assertFalse(matching_process(os.getpid(),'not-the-start-time','/not/a/training/run'))
class ExecutionOrderTests(unittest.TestCase):
 def test_same_scope_full_data_blocks_first(self):
  import matched_fresh_deployment_first as m
  self.assertEqual(set(m.order()),set(m.m.fits()));self.assertEqual(len(m.order()),36)
  for seed in (0,1,2):
   block=m.order()[seed*4:seed*4+4]
   self.assertEqual({c[0] for c in block},{'S7','C7'})
   self.assertEqual({c[1] for c in block},{'direct','residual'})
   self.assertEqual({c[2] for c in block},{seed});self.assertEqual({c[3] for c in block},{8192})
  self.assertTrue(all(c[3]<8192 for c in m.order()[12:]))
if __name__=='__main__':unittest.main()
