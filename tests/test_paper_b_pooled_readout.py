"""Numerical and physical-identity checks for CPU readouts."""
import importlib.util
from pathlib import Path
import numpy as np
p=Path(__file__).resolve().parents[1]/'scripts/paper_b_pooled_readout.py'
spec=importlib.util.spec_from_file_location('pooled',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def test_ridge_matches_augmented_least_squares():
    rng=np.random.default_rng(42);x=rng.normal(size=(12,20));y=rng.normal(size=(12,3));v=rng.normal(size=(5,20));scale=2.3
    predictions=m.ridge(x,y,v,scale)
    z=(x-x.mean(0))/scale
    for i,lam in enumerate(m.LAM):
        coef=np.linalg.lstsq(np.vstack([z,np.sqrt(len(x)*lam)*np.eye(20)]),np.vstack([y-y.mean(0),np.zeros((20,3))]),rcond=None)[0]
        expected=(v-x.mean(0))/scale@coef+y.mean(0)
        np.testing.assert_allclose(predictions[i],expected,rtol=1e-6,atol=1e-7)
def test_mixed_and_pooled_preserve_physical_labels():
    xs=[np.arange(10)[:,None]+100*c for c in range(3)];y=np.arange(10)[:,None];ix=np.array([1,4,7]);assignment=np.arange(10)%3
    for regime in m.REGIMES:
        x,yy=m.samples(xs,y,ix,regime,assignment)
        np.testing.assert_array_equal(x%100,yy)
        assert set(yy[:,0])==set(ix)
