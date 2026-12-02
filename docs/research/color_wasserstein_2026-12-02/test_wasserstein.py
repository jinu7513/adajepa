import numpy as np
from analyze import metrics,w2

def test_identity_permutation_and_paired_counterexample():
 x=np.random.default_rng(1).normal(size=(30,3));y=x[::-1].copy();r=metrics(x,y)
 assert r['w2']==0 and r['paired_rms']>0

def test_translation_and_centered_decomposition():
 x=np.random.default_rng(2).normal(size=(20,8));shift=np.arange(8)/10;y=x+shift;r=metrics(x,y)
 assert np.isclose(r['w2'],np.linalg.norm(shift)) and r['centered_w2']<1e-8

def test_common_rotation_invariance_and_projection_lower_bound():
 rng=np.random.default_rng(3);x=rng.normal(size=(20,8));y=rng.normal(size=(20,8));u=np.linalg.qr(rng.normal(size=(8,8)))[0]
 assert np.isclose(w2(x,y),w2(x@u,y@u)) and w2((x@u)[:,:3],(y@u)[:,:3])<=w2(x,y)+1e-9
