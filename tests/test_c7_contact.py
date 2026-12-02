from types import SimpleNamespace
import numpy as np
import torch
from scripts.diagnose_c7_contact import ContactEnv, phases, forecast


def test_contact_filter_excludes_wall_and_unrelated_collisions():
    env=ContactEnv.__new__(ContactEnv)
    env.agent=object();env.block=object();wall=object()
    env.n_contact_points=0;env.pair_contacts=0;env.pair_impulse=0.
    def arb(a,b):
        return SimpleNamespace(shapes=[SimpleNamespace(body=a),SimpleNamespace(body=b)],
                               contact_point_set=SimpleNamespace(points=[1]),total_impulse=SimpleNamespace(length=3.))
    env._handle_collision(arb(env.block,wall),None,None)
    env._handle_collision(arb(env.agent,wall),None,None)
    assert env.pair_contacts==0 and env.pair_impulse==0
    env._handle_collision(arb(env.block,env.agent),None,None)
    assert env.pair_contacts==1 and env.pair_impulse==3


def test_contact_modes_are_not_motion_labels():
    assert phases([False,True,True,False,False,True])==['free','onset','sustained','release','free','onset']


def test_rollout_cannot_read_future_observations():
    class Model:
        action_dim=1
        def predict(self,z):
            pred=z.clone();pred[...,:2]+=z[...,-1:];return pred
        def visual_only(self,z):return z[...,:2]
    z=torch.arange(24,dtype=torch.float32).reshape(1,8,1,3)
    actual=forecast(Model(),z,2,3)
    changed=z.clone();changed[:,3:,:,:2]=999999
    counterfactual=forecast(Model(),changed,2,3)
    assert all(torch.equal(a,b) for a,b in zip(actual,counterfactual))
