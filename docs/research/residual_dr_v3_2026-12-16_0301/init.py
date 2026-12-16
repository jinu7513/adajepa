from v3 import *
import torch
g=prior();net,_,_=g['make']('C7')
torch.set_grad_enabled(False)
def state(p):return {k:[list(x.shape),hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()] for k,x in p.state_dict().items()}
pre=state(torch.load(g['src'],map_location='cpu',weights_only=False)['predictor']);post=state(net.predictor)
assert pre==post
if len(sys.argv)==1:save('source.json',dict(pre=pre,post=post,missing=[],unexpected=[],source=sha(g['src']),source_config=sha(g['src'].parents[1]/'hydra.yaml'),forward='unknown',palette='unknown',predictor=str(type(net.predictor)),head=str(net.predictor.transformer.norm),optimizer='fresh',wrapper='serialized module',stop_grad=net.stop_grad,concat=net.concat_dim))
hook=[];net.predictor.register_forward_hook(lambda mod,x,y:hook.append(y.detach().clone()))
out=[]
def metrics(z,y,f):
 a=f-y;b=z+f-y;c=z-y
 np.testing.assert_allclose(b-a,z,atol=1e-6)
 power=lambda x:np.mean(x*x)
 return dict(direct=power(a),residual=power(b),copy=power(c),f2=power(f),z2=power(z),dot=(b*z).mean(),Qd=power(a)/power(c) if power(c) else 'NA',Qr=power(b)/power(c) if power(c) else 'NA',ratio=np.sqrt(power(f)/power(z)) if power(z) else 'NA',cos=(b*z).mean()/np.sqrt(power(b)*power(z)) if power(b)*power(z) else 'NA')
for j in (range(32) if len(sys.argv)==1 else range(int(sys.argv[1]),32,3)):
 p=D/f'init{j}.json'
 if not p.exists():
  x,h,u,s,a,b=g['batch'](j);k=ident([a.tolist(),b.tolist(),h.tolist(),u.tolist(),[0,5,10,15]])
  z=torch.stack([net.encode(dict(visual=x[:,i],proprio=h),u) for i in range(3)])
  torch.testing.assert_close(z[...,384:],z[:1,...,384:].expand_as(z[...,384:]))
  r=[]
  for mode in (['train','eval'] if not j else ['train']):
   net.train(mode=='train');torch.manual_seed(20261216+j);rng=torch.get_rng_state()
   pred=[]
   for i in range(3):
    vals=[]
    for typ in ['direct','residual']:
     net.forward_mode=typ;torch.set_rng_state(rng)
     q=net.predict(z[i,:,:3]);raw=hook.pop().unsqueeze(2)
     torch.testing.assert_close(q[...,:394],raw[...,:394]+(z[i,:,:3,...,:394] if typ=='residual' else 0))
     vals.append(raw)
    assert torch.equal(*vals);pred.append(raw)
   if not j:torch.save(dict(z=z,f=torch.stack(pred),window=k),D/f'first_{mode}.pt')
   for channel,sl in [('visual',slice(384)),('proprio',slice(384,394))]:
    for coord in ['raw','state_centered']:
     X=z[...,sl].double().numpy();F=torch.stack(pred)[...,sl].double().numpy()
     if coord!='raw':X=X-X.mean(0);F=F-F.mean(0)
     for i,l in itertools.product(range(3),repeat=2):
      r.append(dict(batch=j,window=k,mode=mode,channel=channel,coordinate=coord,source=i,target=l,**metrics(X[i,:,:3],X[l,:,1:],F[i])))
  save(p,r)
 out.extend(read(p));print(j,flush=True)
 if len(sys.argv)==1:write('initialization.csv',out)
