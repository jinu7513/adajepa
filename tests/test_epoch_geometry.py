import importlib.util
from pathlib import Path
import numpy as np
import torch

spec=importlib.util.spec_from_file_location('epoch_geometry',Path(__file__).parents[1]/'scripts/epoch_geometry.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_capture_partial_and_atomic_replacement(tmp_path):
    d=tmp_path/'checkpoints';d.mkdir()
    source=d/'model_latest.pth'
    torch.save(dict(epoch=2,partial_batch=100),source)
    assert m.capture(tmp_path) is None
    temp=d/'new.pth'
    torch.save(dict(epoch=2,partial_batch=None,x=torch.ones(3)),temp)
    temp.replace(source)
    target=m.capture(tmp_path)
    assert m.capture(tmp_path)==target
    original=target.read_bytes()
    torch.save(dict(epoch=3,partial_batch=1),temp)
    temp.replace(source)
    assert m.capture(tmp_path) is None
    assert target.read_bytes()==original


def test_conflict_preserves_original(tmp_path):
    import pytest
    d=tmp_path/'checkpoints';d.mkdir();source=d/'model_latest.pth'
    torch.save(dict(epoch=1,partial_batch=None,x=1),source)
    target=m.capture(tmp_path);original=target.read_bytes()
    tmp=d/'new.pth';torch.save(dict(epoch=1,partial_batch=None,x=2),tmp);tmp.replace(source)
    with pytest.raises(RuntimeError,match='Conflicting'):
        m.capture(tmp_path)
    assert target.read_bytes()==original


def test_covariance_entropy_centering_and_transition_energy():
    x=np.array([[1,0],[-1,0],[0,1],[0,-1]],dtype=float)
    stats,basis=m.spectrum(x)
    shifted,_=m.spectrum(x+100)
    assert np.isclose(stats['effective_rank'],2)
    assert np.isclose(shifted['effective_rank'],2)
    assert np.isclose(stats['covariance_trace'],4/3)
    nxt=x+np.array([1,0])
    results,_=m.geometry(x,nxt,nxt,previous=basis)
    assert results['prediction_over_copy']==0
    assert np.isclose(results['R_observed']['1'],1)
    assert results['observed_transition']['effective_rank']==0
    assert results['subspace_drift']['1']['mean_sin_squared']<1e-12
    copied,_=m.geometry(x,nxt,x)
    assert copied['prediction_over_copy']==1
    static,_=m.geometry(x,x,x)
    assert static['prediction_over_copy'] is None
