import unittest,tempfile,fcntl,os
from scripts.transition_geometry.s7_off_shared import over_budget,ancestors
class ResourcePolicyTests(unittest.TestCase):
 def test_high_shared_utilization_stops(self):self.assertTrue(over_budget([{'util':95,'memory_mib':5000}]*12,concurrent=True))
 def test_high_solo_utilization_allowed(self):self.assertFalse(over_budget([{'util':100,'memory_mib':5000}]*12,concurrent=False))
 def test_short_burst_allowed(self):self.assertFalse(over_budget([{'util':100,'memory_mib':5000}]*11,concurrent=True))
 def test_memory_limit_always_applies(self):
  for shared in [True,False]:self.assertTrue(over_budget([{'util':10,'memory_mib':21000}],concurrent=shared))
 def test_parent_identity(self):self.assertIn(os.getpid(),ancestors(os.getpid()))
 def test_admission_lock_excludes_second_owner(self):
  with tempfile.NamedTemporaryFile() as t:
   with open(t.name,'a') as a,open(t.name,'a') as b:
    fcntl.flock(a,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with self.assertRaises(BlockingIOError):fcntl.flock(b,fcntl.LOCK_EX|fcntl.LOCK_NB)
if __name__=='__main__':unittest.main()
