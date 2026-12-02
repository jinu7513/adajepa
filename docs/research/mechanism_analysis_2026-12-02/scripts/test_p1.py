import numpy as np
import torch
from p1 import repairs,errors,native_cost,rank_metrics,wrap
from planning.objectives import create_objective_fn

def test_decomposition_and_oracle_limits():
 rng=np.random.default_rng(12);y=rng.normal(size=(32,8));p=rng.normal(size=(32,8))
 e=errors(p,y);assert np.isclose(e['total_error'],e['center_error']+e['response_error'])
 r=repairs(p,y);assert np.allclose(r['C'].mean(0),y.mean(0));assert np.allclose(r['R']-r['R'].mean(0),y-y.mean(0))
 for v in repairs(y,y).values():assert np.allclose(v,y)
 p=y+np.arange(8);assert np.allclose(repairs(p,y)['C'],y)
 assert errors(np.ones_like(y),np.ones_like(y))['response_fidelity'] is None

def test_native_identity_full_rollout_and_endpoint_cost_parity():
 rng=np.random.default_rng(2);y=rng.normal(size=(32,8));g=rng.normal(size=(32,8));nv=6
 cost=native_cost(y,g,nv);assert np.allclose(cost,np.square(y-g).sum(1))
 full={'visual':torch.tensor(y[:,:nv]*np.sqrt(nv))[:,None].repeat(1,4,1),'proprio':torch.tensor(y[:,nv:]*np.sqrt(2))[:,None].repeat(1,4,1)}
 goal={'visual':torch.tensor(g[:,:nv]*np.sqrt(nv))[:,None],'proprio':torch.tensor(g[:,nv:]*np.sqrt(2))[:,None]}
 assert np.allclose(create_objective_fn(1,2,'staged')(full,goal,step=0),cost)
 for v in repairs(y,y).values():assert np.allclose(native_cost(v,g,nv),cost)

def test_wrapping_degenerate_ranks_and_selected_ids():
 assert np.isclose(wrap(2*np.pi+.1),.1)
 t=np.array([3.,1.,2.]);c=np.array([0.,2.,1.]);r=rank_metrics(c,t,np.array([False,True,False]),t)
 assert r['chosen_index']==0 and r['regret']==2 and r['spearman']==-1
 r=rank_metrics(np.ones(3),t,np.zeros(3,bool),t);assert r['spearman'] is None and r['pairwise_agreement']==.5
 r=rank_metrics(np.array([3e-14,1e-14,2e-14]),t,np.zeros(3,bool),t);assert r['pairwise_agreement']==.5 and r['minimum_cost_ties']==3

def test_shuffle_current_only_and_zero_past_preserved():
 a=torch.arange(6*4*10).reshape(6,4,10).float();b=a.clone();b[:,2]=a[:,2].roll(1,0)
 assert torch.equal(a[:,:2],b[:,:2]) and torch.equal(a[:,3:],b[:,3:]) and not torch.equal(a[:,2],b[:,2])
