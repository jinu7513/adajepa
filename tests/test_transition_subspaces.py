import numpy as np
from scripts.probe_transition_subspaces import spectral_rank,fit_pca,energy_ratio,fit_ridge,predict_ridge


def test_rank_distinguishes_state_and_transition_dimensions():
    rng=np.random.default_rng(123)
    state=rng.normal(size=(1000,8));delta=np.zeros_like(state);delta[:,0]=rng.normal(size=1000)
    assert spectral_rank(state)['erank_covariance']>7.8
    assert abs(spectral_rank(delta)['erank_covariance']-1)<1e-10
    assert spectral_rank(np.ones((100,8)))['erank_covariance']==0


def test_covariance_and_singular_entropy_are_distinct_and_scale_invariant():
    x=np.diag([3.,1.]);a=spectral_rank(x,False);b=spectral_rank(10*x,False)
    assert a['erank_covariance']<a['erank_singular']
    assert abs(a['erank_covariance']-b['erank_covariance'])<1e-10


def test_energy_is_ratio_of_sums_not_average_ratios_and_does_not_center_delta():
    delta=np.array([[10.,0.],[0.,1.]])
    assert np.isclose(energy_ratio(delta,np.eye(2),1),100/101)
    assert energy_ratio(np.array([[2.,0.],[2.,0.]]),np.eye(2),1)==1
    assert energy_ratio(np.zeros((2,2)),np.eye(2),1) is None


def test_state_pca_need_not_capture_low_variance_motion_axis():
    rng=np.random.default_rng(7);train=rng.normal(size=(500,3))*[100,10,.1]
    _,u,_=fit_pca(train);delta=np.zeros((100,3));delta[:,2]=1
    assert energy_ratio(delta,u,1)<.001
    assert np.isclose(energy_ratio(delta,u,3),1)


def test_ridge_fitted_on_training_can_predict_held_out_changes():
    rng=np.random.default_rng(4);x=rng.normal(size=(1000,4));w=rng.normal(size=(4,3));y=x@w+2
    fit=fit_ridge(x,y);v=rng.normal(size=(100,4))
    assert np.square(predict_ridge(v,fit)-(v@w+2)).mean()<.0001


def test_numerical_null_axis_is_not_amplified_by_readout():
    rng=np.random.default_rng(83)
    x=rng.normal(size=(1000,2));x[:,1]*=1e-8
    y=(2*x[:,0]+rng.normal(size=1000)*.1)[:,None]
    fit=fit_ridge(x,y)
    # Predictor may leave the encoder's near-null subspace. That tiny train
    # variance must not cause enormous decoded physical displacements.
    v=np.array([[0.,0.],[0.,.1]])
    output=predict_ridge(v,fit)
    assert abs(output[1,0]-output[0,0])<.01

def test_extreme_spectrum_does_not_produce_zero_log_zero_nan():
    x=np.diag([1e150,1e-10])
    r=spectral_rank(x,False)
    assert np.isfinite(r['erank_covariance'])
    assert np.isclose(r['erank_covariance'],1.)
