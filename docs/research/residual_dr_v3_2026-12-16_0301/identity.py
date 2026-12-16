from v3 import *
import torch,copy
from torch.nn.utils import parameters_to_vector as vec
def dot(a,b):return float(a.double()@b.double())
def norm(a):return math.sqrt(dot(a,a))
def ratio(a,b):return a/b if b else None
def stat(G,B,R,V,S,va,vs,A,common):
 t=1.5*(B+R);res=norm(t-G)
 return dict(G=norm(G),B=norm(B),R=norm(R),abs=res,relative=ratio(res,norm(t)),rho=ratio(norm(R),norm(B)),alignment=ratio(dot(G,V),norm(G)*norm(V)),kappa=ratio(dot(B,R),dot(B,B)),app_dot=dot(V,G),state_dot=dot(S,G),app_rate=ratio(dot(V,G),va),state_rate=ratio(dot(S,G),vs),app=va,state=vs,A=A,AoverV=ratio(A,va),common=norm(common),G_common_ratio=ratio(norm(G),norm(common)),common_cos=ratio(dot(G,common),norm(G)*norm(common)))
def calc(z,y,f,params,key,pp=None):
 p=list(params.values())
 def grad(x):
  return vec([a if a is not None else torch.zeros_like(b) for a,b in zip(torch.autograd.grad(x,p,retain_graph=True,allow_unused=True),p)]).detach()
 def ms(a):return a.square().sum(-1).mean()
 c=z-z.mean(0);cn=y-y.mean(0);m=z.mean(0)
 va=ms(c);vs=ms(m-m.reshape(-1,m.shape[-1]).mean(0))
 center=lambda a,b:(a*b.detach()).sum(-1).mean()
 def L(s):
  q=(s+f)[:,None]-y[None,:];return q.square().sum(-1).flatten(2).mean(-1)/2
 on=L(z);sg=L(z.detach());assert torch.equal(on,sg)
 mask=torch.eye(3,dtype=torch.bool)
 S=lambda a:a[mask].mean()
 C=lambda a:a[~mask].mean()
 if pp:
  for fn in [C,S]:
   ga=vec(torch.autograd.grad(fn(on),pp,retain_graph=True));gb=vec(torch.autograd.grad(fn(sg),pp,retain_graph=True));assert torch.equal(ga,gb)
 x=[grad(fn(a)) for fn in [C,S] for a in [on,sg]]
 common=x[2]-x[3];G=x[0]-x[1]-common
 B=grad(center(c,c));R=grad(center(c,cn-c));V=grad(va);T=grad(vs)
 assert torch.allclose(2*B,V,rtol=1e-4,atol=2e-5)
 args=[G,B,R,V,T];va,vs,A=map(float,[va.detach(),vs.detach(),ms(cn-c).detach()])
 r=dict(**key,layer='all',**stat(*args,va,vs,A,common),**{'norm'+str(j):norm(v) for j,v in enumerate(x)})
 r['init_norm']=norm(grad(center(z,z)))
 r['target_vjp_error']=norm(G-1.5*grad(center(z,cn)))
 r['sign_flip']=float(((x[0]*x[1])<0).float().mean())
 r['relative_C']=ratio(norm(G),norm(x[0]))
 r['differential']=r['app_rate']-r['state_rate'] if va and vs else None
 r['pass_check']=norm(G-1.5*(B+R))<=max((1e-8 if z.dtype==torch.float64 else 1e-4)*norm(1.5*(B+R)),(1e-12 if z.dtype==torch.float64 else 2e-6)*max(map(norm,x)))
 logs=[r];offset=0
 for name,v in params.items():
  sl=slice(offset,offset+v.numel());offset+=v.numel()
  logs.append(dict(**key,layer=name,**stat(*(a[sl] for a in args),va,vs,A,common[sl])))
 pairs=[dict(**key,i=i,j=j,ON=float(on[i,j].detach()),SG=float(sg[i,j].detach())) for i,j in itertools.product(range(3),repeat=2)]
 return logs,pairs,args+[common]
def test():
 torch.manual_seed(13)
 p=torch.randn(4,6,dtype=torch.double,requires_grad=True);q=torch.randn(6,6,dtype=torch.double,requires_grad=True)
 z=torch.randn(3,3,4,dtype=torch.double)@p
 for typ,v,y in [('copy',z,z.detach()),('negative',z,-z.detach()),('replicate',z[:1].expand_as(z),z.detach()),('random',z,torch.randn_like(z))]:
  r,_,(G,B,R,*_)=calc(v,y,v@q,dict(p=p),dict(model=typ),[q])
  assert r[0]['pass_check']
  if typ=='copy':assert norm(R)==0
  if typ=='negative':torch.testing.assert_close(G,-1.5*B)
  if typ=='replicate':assert norm(G)<1e-12
  direct=lambda flag:v@q
  assert torch.equal(direct(True),direct(False))
  a=torch.stack([.5*(v+v@q-y.roll(i,0)).square().sum(-1).mean() for i in [1,2]])
  torch.testing.assert_close(a.mean(),.5*((v+v@q)[:,None]-y[None,:]).square().sum(-1)[~torch.eye(3,dtype=torch.bool)].mean())
  for prob in [.25,.5,2/3,.75,1]:
   def obj(x):
    l=.5*((x+v@q)[:,None]-y[None,:]).square().sum(-1);d=torch.eye(3,dtype=torch.bool)
    return prob*(l[~d].mean()-l[d].mean())
   torch.testing.assert_close(torch.autograd.grad(obj(v)-obj(v.detach()),p,retain_graph=True)[0].flatten(),prob*G)
 save('synthetic.json',dict(passed=True,relative_tol=1e-8))
if __name__=='__main__':
 test()
 g=prior();torch.set_num_threads(3)
 out=[];pairs=[];allg=[]
 for label,j,train in [('source',0,False),('source',0,True),('source',1,False),('C7',0,False),('S7',0,False),('source',2,False),('C7pilot',0,False),('S7pilot',0,False)]:
  key=dict(model=label,batch=j,mode='train' if train else 'eval')
  stash=D/f"grad_{label}_{j}_{train}.pt"
  if not stash.exists():
   net,_,_=g['make']('C7')
   if label.endswith('pilot'):
    ck=torch.load(V/(label[:2]+'.pt'),map_location='cpu',weights_only=False);assert ck['end']==10;net.load_state_dict(ck['net']);del ck
   elif label!='source':
    ck=torch.load(cp(label),map_location='cpu',weights_only=False)
    for name in ['encoder','predictor','action_encoder','proprio_encoder']:getattr(net,name).load_state_dict(ck[name].state_dict())
    del ck
   net.train(train);x,h,u,_,a,b=g['batch'](j);n=3
   key.update(n=n,window=ident([a[:n].tolist(),b[:n].tolist(),h[:n].tolist(),u[:n].tolist(),[0,5,10,15]]))
   z=torch.stack([net.encode(dict(visual=x[:n,i],proprio=h[:n]),u[:n]) for i in range(3)])
   f=[]
   for i in range(3):
    torch.manual_seed(541);f.append(net.predictor(z[i,:,:3,0])[...,:384])
   logs,prs,gs=calc(z[:,:,:3,0,:384],z[:,:,1:,0,:384].detach(),torch.stack(f),dict(sorted(net.encoder.named_parameters())),key,list(net.predictor.parameters()))
   torch.save((logs,prs,gs if label=='source' and not train else None),D/'gr.tmp');(D/'gr.tmp').replace(stash)
   del net,z,f,gs
  logs,prs,gs=torch.load(stash,weights_only=False)
  if gs:allg.append(gs)
  print(logs[0],flush=True)
  out+=logs;pairs+=prs;write('gradient_contrasts.csv',out);write('gradient_pairs.csv',pairs)
  if len(allg)>1:
   xs=[torch.stack(a).mean(0) for a in zip(*allg)]
   rr=[r for r in out if r['model']=='source' and r['mode']=='eval' and r['layer']=='all']
   write('gradient_mean.csv',[dict(n=len(rr),**stat(*xs[:5],*[np.mean([r[k] for r in rr]) for k in ['app','state','A']],xs[-1]))])
