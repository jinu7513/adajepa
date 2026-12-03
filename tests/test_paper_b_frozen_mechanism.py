"""Scientific identities, adversarial pairing, and native metric controls."""
from pathlib import Path
import sys
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from paper_b_frozen_mechanism import pca,paired,physical_terms
from paper_b_mechanism_bridge import agreement
sys.path.insert(0,str(ROOT/'docs/research/subspace_geometry_followup_2026-12-02'))
from metrics import elite_weights

def test_rank_deficient_pca_preserves_head_tail_energy():
    rng=np.random.default_rng(9);x=rng.normal(size=(7,20));u,_=pca(x);e=rng.normal(size=(11,20));q=e@u
    for k in [1,4,8,16]:np.testing.assert_allclose(np.sum(q[:,:k]**2,1)+np.sum(q[:,k:]**2,1),np.sum(e**2,1),atol=1e-10)

def test_readout_offset_cancels_and_physical_cross_term_is_required():
    rng=np.random.default_rng(3);z=rng.normal(size=(12,5));e=rng.normal(size=z.shape);truth=rng.normal(size=(12,2));probe={'mean':rng.normal(size=5),'scale':2.7,'coef':rng.normal(size=(5,6)),'bias':rng.normal(size=6)}
    t,w=physical_terms(e,z,truth,probe)
    actual=(z-probe['mean'])/probe['scale']@probe['coef']+probe['bias'];pred=(z+e-probe['mean'])/probe['scale']@probe['coef']+probe['bias']
    np.testing.assert_allclose((pred-actual)[:,2:4],e@w.T,atol=1e-12)
    np.testing.assert_allclose(t['physical_sq'],np.sum((pred[:,2:4]-truth)**2,1),atol=1e-12)
    np.testing.assert_allclose(t['physical_sq'],t['floor_sq']+t['weighted_sq']+t['cross'],atol=1e-12)
    _,s,v=np.linalg.svd(w,full_matrices=False);np.testing.assert_allclose(np.sum((e@v.T)**2*s*s,1),t['weighted_sq'])

def test_better_weighted_prediction_can_worsen_physical_prediction():
    probe={'mean':np.zeros(2),'scale':1.,'coef':np.array([[0,0,1.,0],[0,0,0,1.]]),'bias':np.zeros(4)}
    z=np.array([[2.,0.]]);truth=np.zeros((1,2));direct=np.array([[-2.,0.]]);residual=np.zeros((1,2))
    d,_=physical_terms(direct,z,truth,probe);r,_=physical_terms(residual,z,truth,probe)
    assert r['weighted_sq'][0]<d['weighted_sq'][0] and r['physical_sq'][0]>d['physical_sq'][0]

def test_pairing_rejects_permuted_actions_and_states():
    a={'pairs':np.array([[1,0],[2,0]]),'states':np.arange(12).reshape(2,2,3),'actions':np.array([[1,2],[3,4]]),'z':np.zeros((2,4,404))}
    paired(a,a)
    for key in ['pairs','states','actions']:
        b={**a,key:a[key][::-1]}
        with pytest.raises(AssertionError):paired(a,b)

def test_tied_planner_scores_are_uniform_and_agreement_half():
    w=elite_weights(np.ones(32),5);np.testing.assert_allclose(w,np.full(32,1/32))
    assert agreement(np.ones(32),np.arange(32))==.5
    assert agreement(np.arange(32),np.arange(32))==1
    assert agreement(-np.arange(32),np.arange(32))==0

def test_native_scaled_cost_parity():
    rng=np.random.default_rng(2);v=rng.normal(size=(32,384));p=rng.normal(size=(32,10));cached=np.c_[v/np.sqrt(384),p/np.sqrt(10)]
    np.testing.assert_allclose(np.sum(cached**2,1),np.mean(v*v,1)+np.mean(p*p,1),atol=1e-12)
