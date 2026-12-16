from v3 import *
import torch,copy,skip
from identity import norm
g=prior();torch.set_num_threads(2)
net,inv,opts=g['make']('C7');state=copy.deepcopy(net.state_dict())
p=net.predictor.transformer.norm
assert len(p.weight)==404
x,h,u,s,ep,b=g['batch'](0);x=x[:4];u=u[:4]
o=dict(visual=x[:,0],visual_target=x[:,1],proprio=h[:4])
ans=[];layers=[]
for typ in ['original','small','zero','scaled']:
 net.load_state_dict(state);net.zero_grad();net.train()
 with torch.no_grad():
  if typ=='small':p.weight[:384].normal_(0,.001,generator=torch.Generator().manual_seed(16));p.bias[:384].zero_()
  if typ=='zero':p.weight[:384].zero_();p.bias[:384].zero_()
  if typ=='scaled':p.weight[:384].mul_(.001);p.bias[:384].mul_(.001)
 for name,t in net.state_dict().items():
  if name in ('predictor.transformer.norm.weight','predictor.transformer.norm.bias'):assert torch.equal(state[name][384:],t[384:])
  else:assert torch.equal(state[name],t)
 torch.manual_seed(16);src=[]
 hook=net.predictor.register_forward_hook(lambda mod,i,v:src.append((i[0],v)))
 pred,_,_,loss,co=net(o,u);hook.remove()
 z,f=src[0];z=z[:,:,:384];f=f[:,:,:384]
 with torch.no_grad():
  true=net.encode_obs(o)['visual'][:,1:,0];delta=true-z
  rms=lambda t:float(t.square().mean().sqrt())
  ans.append(dict(variant=typ,raw=rms(f),source=rms(z),delta=rms(delta),ratio=rms(f)/rms(z),ratio_delta=rms(f)/rms(delta),cross_loss=float(loss.detach())))
 loss.backward()
 for name,t in net.named_parameters():
  if name.startswith(('encoder.','predictor.')):layers.append(dict(variant=typ,layer=name,gradient=norm(t.grad.flatten()) if t.grad is not None else 0))
 write('calibration.csv',ans);write('calibration_layers.csv',layers)
