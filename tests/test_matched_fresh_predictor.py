"""Scientific-contract and execution-boundary checks, CPU only."""
import importlib.util,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('matched',ROOT/'scripts/matched_fresh_predictor.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
sys.path.insert(0,str(m.LIVE))

def test_response_controls_and_common_anchor():
 y=np.random.default_rng(12).normal(size=(32,384))
 exact=m.response_metrics(y,y);assert exact['response_nse']==0 and abs(exact['response_cosine']-1)<1e-10
 shifted=m.response_metrics(y+4,y);assert shifted['response_nse']<1e-25 and abs(shifted['centroid_mse']-16)<1e-10
 zero=m.response_metrics(np.zeros_like(y),y);assert zero['response_nse']==1 and zero['response_cosine'] is None
 twice=m.response_metrics(2*y,y);assert abs(twice['amplitude_ratio']-2)<1e-12 and abs(twice['response_nse']-1)<1e-12

def test_native_cost_preserves_separate_visual_proprio_normalizers():
 p=np.zeros((2,394),dtype=np.float32);p[0,:384]=1;p[1,384:]=1
 np.testing.assert_allclose(m.native_endpoint_cost(p,np.zeros(394,dtype=np.float32)),[1,1])

def test_same_color_schedule_and_nested_data():
 for n in (1024,4096,8192):
  a=np.random.default_rng(20261206);b=np.random.default_rng(20261206)
  for step in range(100):
   x,c=m.sample(a,n);xx,cc=m.sample(b,n);assert np.array_equal(x,xx) and np.array_equal(c,cc)
   assert x.max()<n and c.max()<3
 order=np.random.default_rng(20261206).permutation(8192);assert set(order[:1024])<set(order[:4096])<set(order)
 assert len(m.fits())==36 and sum(c[3]==8192 for c in m.fits())*2==24

def test_budget_bounds_and_no_unadmitted_run(monkeypatch):
 assert m.budget_reason(100,0,57600,40*1024**3) is None
 assert m.budget_reason(57581,0,57600,40*1024**3)=='gpu_time_ceiling'
 assert m.budget_reason(0,39*1024**3,57600,40*1024**3)=='storage_guard_margin'
 monkeypatch.delenv('ADAJEPA_QUEUE_OWNS_GPU',raising=False)
 import pytest
 with pytest.raises(RuntimeError,match='admission'):m.run()

def test_cached_rollout_matches_native_for_direct_and_residual():
 from scripts.frozen_predictor_study import fresh
 from omegaconf import OmegaConf
 from models.visual_world_model import VWorldModel
 # Use the actual method, with encoding stubbed to the identical cached history.
 # This isolates action reinsertion and horizon indexing without image inference.
 from types import SimpleNamespace
 torch.set_num_threads(2);cfg=OmegaConf.load(m.ROOT/'C7/hydra.yaml')
 for mode in ('direct','residual'):
  net=fresh(cfg,0,'cpu').eval();z=torch.randn(2,3,404);act=torch.randn(2,5,10)
  obj=SimpleNamespace(predictor=net,num_hist=3,forward_mode=mode,concat_dim=1,action_dim=10)
  obj.encode=lambda obs,aa:z[:,:,None].clone()
  obj.predict=lambda zz:VWorldModel.predict(obj,zz)
  obj.replace_actions_from_z=lambda zz,aa:torch.cat([zz[...,:394],aa[:,:,None]],-1)
  obj.separate_emb=lambda zz:(zz[...,:394],zz[...,394:])
  with torch.no_grad():
   for h in (1,3):
    _,p=VWorldModel.rollout(obj,{'visual':torch.empty(2,3,1)},act[:,:h+2])
    actual=m.rollout(net,z,act,h,mode)
    torch.testing.assert_close(actual,p[:,-1,0,:394])

def test_supervisor_stops_only_its_child_at_budget(monkeypatch,tmp_path):
 import os,json,time,pytest
 dest=tmp_path/'study';dest.mkdir();queue=tmp_path/'queue';q=queue/'jobs'/m.JOB;q.mkdir(parents=True)
 (dest/'runner.py').write_text('import time\ntime.sleep(120)\n')
 (q/'status.json').write_text(json.dumps(dict(state='running',pid=os.getppid(),gpu=0)))
 monkeypatch.setattr(m,'DEST',dest);monkeypatch.setattr(m,'QUEUE',queue);monkeypatch.setattr(m,'LIVE',tmp_path);monkeypatch.setattr(m,'PYTHON',sys.executable)
 monkeypatch.setattr(m,'validate',lambda:dict(gpu_seconds=21,storage_bytes=40*1024**3))
 monkeypatch.setenv('ADAJEPA_QUEUE_OWNS_GPU','1');monkeypatch.setenv('CUDA_VISIBLE_DEVICES','0')
 start=time.monotonic()
 with pytest.raises(AssertionError,match='partial artifacts'):m.run()
 assert time.monotonic()-start<15
 result=json.loads((dest/'execution_result.json').read_text());assert result['stop_reason']=='gpu_time_ceiling' and result['exit_code']<0
 assert not (dest/'complete.json').exists()
