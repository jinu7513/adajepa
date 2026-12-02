import torch
from scripts.frozen_predictor_study import predictor_output,state_hash
from models.vit import ViTPredictor

def test_direct_residual_difference_is_visual_and_proprio_skip_only():
 torch.manual_seed(1);net=ViTPredictor(num_patches=1,num_frames=3,dim=404,depth=1,heads=2,mlp_dim=32,dropout=0).eval();x=torch.randn(2,3,404)
 d=predictor_output(net,x,'direct');r=predictor_output(net,x,'residual')
 assert torch.allclose(r[...,:394]-d[...,:394],x[...,:394],atol=3e-7)
 assert torch.equal(r[...,394:],d[...,394:])

def test_causal_predictor_no_future_leak_and_immutable_targets():
 torch.manual_seed(2);net=ViTPredictor(num_patches=1,num_frames=3,dim=404,depth=1,heads=2,mlp_dim=32,dropout=0).eval();x=torch.randn(2,3,404);y=x.clone();y[:,2]+=100
 assert torch.allclose(net(x)[:,:2],net(y)[:,:2])
 target=torch.randn(2,3,394);copy=target.clone();loss=((predictor_output(net,x,'residual')[...,:394]-target)**2).mean();loss.backward()
 assert target.grad is None and torch.equal(target,copy)
 assert all(p.grad is not None for p in net.parameters())

def test_cached_predictor_wrapper_matches_native_world_model_predict():
 from types import SimpleNamespace
 from models.visual_world_model import VWorldModel
 torch.manual_seed(4);net=ViTPredictor(num_patches=1,num_frames=3,dim=404,depth=1,heads=2,mlp_dim=32,dropout=0).eval();x=torch.randn(2,3,404)
 for mode in ['direct','residual']:
  stub=SimpleNamespace(predictor=net,forward_mode=mode,concat_dim=1,action_dim=10)
  native=VWorldModel.predict(stub,x.unsqueeze(2)).squeeze(2)
  assert torch.equal(native,predictor_output(net,x,mode))
