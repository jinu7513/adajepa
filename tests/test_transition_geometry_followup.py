import numpy as np
import pytest
from scripts.transition_geometry.counterfactual import render_pair, candidate_actions,validate_bank_arrays,branch,build_bank
from scripts.transition_geometry.effect_analysis import effect_spectrum
from scripts.diagnose_c7_contact import ContactEnv


def test_live_color_pixels_change_and_physics_and_original_paint_do_not():
    env=ContactEnv(with_velocity=True);env.pair_contacts=0;env.pair_impulse=0.
    env.prepare(123,np.array([100.,100.,250.,250.,.2,0.,0.]))
    colors=[s.color for s in env.block.shapes]
    baseline=env._render_frame('rgb_array').copy()
    pair=render_pair(env)
    assert np.count_nonzero(pair[0]!=pair[1])>100
    # Red block pixels, not just a change in metadata.
    assert np.any((pair[1,...,0]>200)&(pair[1,...,1]<60)&(pair[1,...,2]<60))
    assert [s.color for s in env.block.shapes]==colors
    assert np.array_equal(baseline,env._render_frame('rgb_array'))
    env.close()


def test_resume_proposals_independent_of_previous_states():
    base=np.zeros((15,2))
    uninterrupted=[candidate_actions(base,32,17,i) for i in range(5)]
    resumed=candidate_actions(base,32,17,4)
    assert np.array_equal(uninterrupted[4],resumed)
    assert not np.array_equal(uninterrupted[3],resumed)
    assert (abs(resumed)<=1).all()


def test_null_effect_spectrum_does_not_invent_directions():
    power,basis,rank=effect_spectrum(np.zeros((32,8)),4)
    assert rank==0 and basis.shape==(8,0) and power.sum()==0
    x=np.zeros((32,8));x[:,0]=np.arange(32)-15.5
    p,b,r=effect_spectrum(x,4)
    assert b.shape==(8,1) and r==pytest.approx(1)
    assert p.sum()==pytest.approx(np.square(x).sum()/4)


def test_reject_legacy_bank_without_contract(tmp_path):
    np.savez(tmp_path/'start_000.npz',actions=np.zeros((2,5,2)))
    with pytest.raises(ValueError,match='legacy'):build_bank(tmp_path,1,2,1)


def test_render_does_not_change_future_contact_trajectory():
    state=np.array([230.,190.,250.,250.,.2,5.,0.])
    a,b=ContactEnv(with_velocity=True),ContactEnv(with_velocity=True)
    for env in [a,b]:
        env.pair_contacts=0;env.pair_impulse=0.;env.prepare(17,state)
    for i in range(15):
        render_pair(a)
        _,sa,ca,_,_=a.measured_step(np.array([.1,.2]))
        _,sb,cb,_,_=b.measured_step(np.array([.1,.2]))
        assert np.array_equal(sa,sb) and ca==cb
    a.close();b.close()

def test_existing_deployment_color_configuration_precedes_setup():
    env=ContactEnv(with_velocity=True);env.pair_contacts=0;env.pair_impulse=0.
    state=np.array([100.,100.,250.,250.,.2,0.,0.])
    env.update_env({'color':'Red'});env.prepare(123,state)
    image=env._render_frame('rgb_array')
    assert np.any((image[...,0]>200)&(image[...,1]<60)&(image[...,2]<60))
    env.close()


def test_bank_contract_and_resume_reproduce_action_and_state_arrays(tmp_path):
    build_bank(tmp_path,2,2,1)
    original=dict(np.load(tmp_path/'start_001.npz'))
    (tmp_path/'start_001.npz').unlink();(tmp_path/'start_001.json').unlink()
    build_bank(tmp_path,2,2,1)
    resumed=dict(np.load(tmp_path/'start_001.npz'))
    for key in original:assert np.array_equal(original[key],resumed[key]),key
    with pytest.raises(ValueError,match='contract'):build_bank(tmp_path,2,2,3)


def test_legacy_set_state_is_not_a_read_only_render_operation():
    env=ContactEnv(with_velocity=True);env.pair_contacts=0;env.pair_impulse=0.
    state=np.array([100.,100.,250.,250.,.2,25.,0.])
    env.prepare(123,state)
    env._set_state(state)
    assert not np.array_equal(np.array(env.agent.position),state[:2])
    env.close()

def test_zero_action_effect_energy_is_undefined_not_perfect_prediction():
    from scripts.transition_geometry.counterfactual import bootstrap_ratio
    r=bootstrap_ratio([0,0],[0,0],np.array([[0,1],[1,1]]))
    assert r['fidelity_ratio_of_sums'] is None and r['low'] is None
    assert r['undefined_bootstrap_resamples']==2

def test_actual_rollout_executes_exact_candidate_chunks_without_future_frames():
    import torch
    from types import SimpleNamespace
    from models.visual_world_model import VWorldModel
    class Toy:
        predictor=SimpleNamespace(uses_transition_film=False)
        num_hist=3
        def encode(self,obs,act):
            assert obs['visual'].shape[1]==3
            return torch.cat([obs['visual'],act],dim=-1).unsqueeze(2)
        def predict(self,z):return torch.cat([z[...,:1]+z[...,1:],z[...,1:]],dim=-1)
        def replace_actions_from_z(self,z,act):return torch.cat([z[...,:1],act.unsqueeze(2)],dim=-1)
        def separate_emb(self,z):return {'visual':z[...,:1]},z[...,1:]
    obs={'visual':torch.tensor([[[0.],[1.],[3.]]])}
    for candidates in [[4.],[4.,5.,6.]]:
        act=torch.tensor([[[1.],[2.]]+[[a] for a in candidates]])
        _,z=VWorldModel.rollout(Toy(),obs,act)
        assert z.shape[1]==3+len(candidates)
        assert z[0,-1,0,0].item()==3+sum(candidates)

def test_exact_pose_renderer_never_steps_physics_and_matches_requested_pose():
    from scripts.transition_geometry.remeasure import render_exact_pose
    env=ContactEnv(with_velocity=True);env.pair_contacts=0;env.pair_impulse=0.
    state=np.array([100.,110.,250.,260.,.2,25.,15.])
    env.prepare(123,state)
    # Fail immediately if a hidden physics step occurs during rendering.
    def forbidden(*args,**kwargs):raise AssertionError('Physics step during pose render')
    env.space.step=forbidden
    img=render_exact_pose(env,state)
    assert img.ndim==3
    assert np.array_equal(np.array(env.agent.position),state[:2])
    assert np.array_equal(np.array(env.block.position),state[2:4])
    assert env.block.angle==state[4]
    env.close()

def test_exact_pose_pixels_follow_translation_without_physics_step():
    from scripts.transition_geometry.remeasure import render_exact_pose
    env=ContactEnv(with_velocity=True);env.pair_contacts=0;env.pair_impulse=0.
    state=np.array([100.,100.,250.,250.,.2,0.,0.]);env.update_env({'color':'Red'});env.prepare(123,state)
    def forbidden(*args,**kwargs):raise AssertionError('physics step')
    env.space.step=forbidden
    def centroid(im):
        y,x=np.where((im[...,0]>200)&(im[...,1]<60)&(im[...,2]<60))
        return np.array([x.mean(),y.mean()])
    a=render_exact_pose(env,state);state[2]+=100;b=render_exact_pose(env,state)
    expected=100*a.shape[1]/env.window_size
    shift=centroid(b)-centroid(a)
    assert abs(shift[0]-expected)<1 and abs(shift[1])<1
    # Returning to the old pose must also restore the rendered image exactly.
    state[2]-=100
    assert np.array_equal(a,render_exact_pose(env,state))
    env.close()
