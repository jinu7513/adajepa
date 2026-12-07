import importlib.util,json
from pathlib import Path
import numpy as np
import pytest
import torch
spec=importlib.util.spec_from_file_location('pilot',Path(__file__).parents[1]/'scripts/oracle_visual_pilot.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def test_factorial_errors_and_reference_dependence():
 truth=torch.tensor([[1.,3.],[3.,-1.],[8.,4.]])
 errors=torch.tensor([[2.,-1.],[-3.,2.],[1.,5.]])
 pred=truth+errors
 torch.testing.assert_close(m.repaired(pred,truth,'B')-truth,errors-errors[:1])
 torch.testing.assert_close(m.repaired(pred,truth,'C')-truth,errors[:1].expand_as(errors))
 torch.testing.assert_close(m.repaired(pred,truth,'D'),truth)
 assert m.repaired(pred,truth,'A') is pred
 perm=torch.tensor([1,0,2]);assert not torch.equal(m.repaired(pred,truth,'B')[perm],m.repaired(pred[perm],truth[perm],'B'))

def test_rng_isolation():
 import random
 random.seed(7);np.random.seed(7);torch.manual_seed(7)
 before=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone())
 with m.preserve_rng():random.seed(123);np.random.seed(123);torch.manual_seed(123)
 assert before[0]==random.getstate();np.testing.assert_array_equal(before[1][1],np.random.get_state()[1]);assert torch.equal(before[2],torch.get_rng_state())

def test_replay_keeps_prefix_and_frameskip():
 class Env:
  def rollout(self,seed,initial,actions):
   states=np.concatenate([np.array([initial]),initial+np.cumsum(actions,axis=0)])
   return {'visual':states.copy(),'proprio':states.copy()},states
 prefix=np.array([[2.],[3.]]);candidate=np.array([[5.],[7.],[11.],[13.]])
 obs,states=m.replay(Env(),1,np.array([1.]),prefix,candidate,2)
 np.testing.assert_array_equal(states[:,0],[6.,18.,42.]);np.testing.assert_array_equal(obs['visual'],states)

def test_terminal_rejects_partial_and_summary_mismatch(tmp_path):
 rows=[dict(sample_idx=i,step=1,success=True) for i in range(8)]
 def write(rows):
  (tmp_path/'per_iter_logs.json').write_text('\n'.join(map(json.dumps,rows)))
 write(rows)
 for n in ['weights_unchanged','targets_verified']:(tmp_path/(n+'.json')).write_text('{"state":"passed"}')
 (tmp_path/'logs.json').write_text('{"final_eval/success_rate":1}')
 np.savez(tmp_path/'physical_trajectories.npz',states=np.zeros((8,2,7)),success=np.ones(8,dtype=bool))
 assert m.terminal(tmp_path)==8
 write(rows[:-1])
 with pytest.raises(AssertionError):m.terminal(tmp_path)
 write(rows);(tmp_path/'logs.json').write_text('{"final_eval/success_rate":0}')
 with pytest.raises(AssertionError):m.terminal(tmp_path)

def test_run_rejects_non_queue_admission(monkeypatch):
 monkeypatch.setattr(m,'read',lambda p:dict(state='running',pid=-100,gpu=0))
 monkeypatch.delenv('ADAJEPA_QUEUE_OWNS_GPU',raising=False)
 with pytest.raises(AssertionError):m.run()
