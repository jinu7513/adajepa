import numpy as np
from scripts.audit_transition_subspaces import principal_angles,paired_cosine,independent_spectrum
from scripts.probe_transition_subspaces import spectral_rank


def test_principal_angles_ignore_basis_sign_and_rotation():
    u=np.eye(6)[:,:2];rotation=np.array([[0.,-1.],[1.,0.]])
    same=principal_angles(u,u@rotation)
    assert max(same['angles_deg'])<1e-6
    orthogonal=principal_angles(u,np.eye(6)[:,2:4])
    assert np.allclose(orthogonal['angles_deg'],90)


def test_paired_cosine_reports_zero_vectors_and_differs_from_span():
    x=np.array([[1.,0.],[0.,1.],[0.,0.]])
    c=paired_cosine(x,-x)
    assert c['n_valid']==2 and c['n_zero_norm_excluded']==1 and c['mean']==-1
    assert principal_angles(np.eye(2),-np.eye(2))['mean_angle_deg']==0


def test_independent_covariance_rank_matches_svd_and_centering():
    rng=np.random.default_rng(7);x=rng.normal(size=(100,20))*np.arange(1,21)
    for centered in [True,False]:
        a=independent_spectrum(x,centered);b=spectral_rank(x,centered)
        assert abs(a['erank_covariance']-b['erank_covariance'])<1e-10
        assert abs(a['erank_singular']-b['erank_singular'])<1e-10
    shifted=x+10000
    assert abs(independent_spectrum(x,True)['erank_covariance']-independent_spectrum(shifted,True)['erank_covariance'])<1e-10
    assert independent_spectrum(shifted,False)['erank_covariance']<1.01
