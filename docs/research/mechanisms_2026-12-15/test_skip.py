from local15 import *
import torch,copy,hydra,skip
from models.observed_delta_inverse import ObservedDeltaInverse
from models.sigreg import sigreg
from omegaconf import OmegaConf
from types import SimpleNamespace
from utils import seed
seed(0)
cfg=OmegaConf.load(folder('S7')/'hydra.yaml')
state=torch.load(cfg.training.initial_checkpoint,map_location='cpu',weights_only=False)
wm=hydra.utils.instantiate(cfg.model,**{k:state[k] for k in ['encoder','predictor','proprio_encoder','action_encoder']},decoder=None,proprio_dim=10,action_dim=10,concat_dim=1,num_action_repeat=1,num_proprio_repeat=1,stop_grad=True,encoder_eval_mode=True).requires_grad_(True).train()
head=ObservedDeltaInverse()
x,h,u,s,ep,start=torch.load(V/'batch0.pt',weights_only=True)
x=x[:4];u=u[:4]
o=dict(visual=x[:,0],visual_target=x[:,1].clone().requires_grad_(),proprio=h[:4])
opt=torch.optim.Adam(wm.encoder.parameters(),lr=1e-5)
initial=copy.deepcopy(wm.state_dict());rng=torch.get_rng_state()
flat=lambda xs:torch.cat([x.detach().reshape(-1) for x in xs])
def run(mode):
    wm.load_state_dict(initial);wm.zero_grad();torch.set_rng_state(rng);wm._capture_source=True
    if mode!='orig':skip.install(mode=='sg')
    src=[]
    hook=wm.predictor.register_forward_pre_hook(lambda m,inp:src.append(inp[0]))
    pred,_,_,loss,co=wm(o,u);hook.remove()
    z=wm.encode_obs(o)['visual']
    aux=.1*head(z,u)+.01*sigreg(z,generator=torch.Generator().manual_seed(0))
    params=list(wm.encoder.parameters())
    def grad(l,p):return torch.autograd.grad(l,p,retain_graph=True)
    ag=flat(grad(aux,params))
    enc=flat(grad(loss,params));pg=flat(grad(loss,tuple(wm.predictor.parameters())))
    assert torch.autograd.grad(loss,o['visual_target'],allow_unused=True,retain_graph=True)[0] is None
    out=grad(loss,pred)[0]
    indirect=grad(loss,src[0])[0].view_as(out)
    if mode!='orig':
        whole=grad(loss,wm._probe_source)[0]
        expected=out.clone()
        if mode=='sg':expected[...,:384]=0
        torch.testing.assert_close(whole,indirect+expected,atol=1e-7,rtol=1e-5)
        direct=out.clone();direct[...,384:]=0
        skipg=flat(grad((wm._probe_source*direct.detach()).sum(),params))
    else:skipg=None;whole=None
    optimizer=torch.optim.Adam(params,lr=1e-5)
    optimizer.load_state_dict(copy.deepcopy(opt.state_dict()))
    (loss+aux).backward();optimizer.step()
    return dict(output=pred.detach(),components=torch.stack([*co.values(),aux]).detach(),aux=ag,predgrad=pg,enc=enc,skip=skipg,whole=whole,indirect=indirect,post=flat(params),rng=torch.get_rng_state())
ref=run('orig');a=run('standard');b=run('sg')
for k in ['output','components','aux','predgrad','enc','post','rng']:
    torch.testing.assert_close(ref[k],a[k],rtol=0,atol=0)
    if k not in ['enc','post']:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
err=(a['enc']-b['enc']-a['skip']).norm()/a['skip'].norm()
assert err<.001 and b['indirect'][...,:384].norm()>0 and b['enc'].norm()>0 and (a['post']-b['post']).norm()>0
for concat in [0,1]:
    z=torch.randn(2,3,4,9,requires_grad=True)
    mod=SimpleNamespace(forward_mode='residual',concat_dim=concat,action_dim=2,proprio_dim=2,predictor=torch.nn.Linear(9,9))
    gs=[]
    for flag in [False,True]:
        mod.block_visual_skip=flag
        y=skip.VWorldModel.predict(mod,z);gs.append(torch.autograd.grad(y.sum(),z)[0])
    diff=torch.zeros_like(z)
    if concat:diff[...,:5]=1
    else:diff[:,:,:-2]=1
    torch.testing.assert_close(gs[0]-gs[1],diff)
save('skip_test.json',dict(native=sha(L/'models/visual_world_model.py'),patch=sha('skip.py'),batch=4,forward_max_error=0,predictor_grad_max_error=0,aux_grad_max_error=0,encoder_relative_error=err.item(),indirect_norm=b['indirect'][...,:384].norm().item(),encoder_update_gap=(a['post']-b['post']).norm().item(),passed=True))
