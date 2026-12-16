from identity import *
from torch.nn.utils import vector_to_parameters
g=prior();torch.set_num_threads(3)
net,inv,opts=g['make']('C7')
label=sys.argv[1] if len(sys.argv)>1 else 'source'
if label!='source':
 ck=torch.load(V/f'{label}.pt',map_location='cpu',weights_only=False)
 assert ck['end']==10 and all(float(x['step'])==11 for x in ck['opt'][0]['state'].values())
 net.load_state_dict(ck['net']);inv.load_state_dict(ck['inv'])
initial=copy.deepcopy(net.state_dict());params=list(net.encoder.parameters());theta=vec(params).detach().clone()
probe=torch.load(V/'probe.pt',weights_only=True)[0][:4]
def grad(l,ps=params,retain=True):return vec(torch.autograd.grad(l,ps,retain_graph=retain)).detach()
def geom(z):
 z=z.double();m=z.mean(1);v=m-m.flatten(0,1).mean(0)
 return [(z-m[:,None]).square().sum(-1).mean(),v.square().sum(-1).mean()]
def geo(x):return geom(net.encoder(net.encoder_transform(x.flatten(0,2))).reshape(*x.shape[:3],384))
def measure(x):
 a=geo(x);return [float(l.detach()) for l in a],[grad(a[0]),grad(a[1],retain=False)]
pv,pg=measure(probe)
def compute(j,kind):
 net.load_state_dict(initial)
 x,h,u,s,a,b=g['batch'](j);ds=g['data'];cs=g['colors'];n=32 if kind=='native_pairs' else 4
 local=x[:4,:,:3];lv,lg=measure(local);results=[];steps={};grads={}
 for regime in ['S','C']:
  ds.color_pair_mode='same_window_random' if regime=='S' else 'cross_window_random'
  pairs=[ds.pair_for(i,t) for i,t in zip(a,b)]
  for skip in ['ON','SG']:
   key=regime+skip
   torch.manual_seed(8192+j)
   if kind=='native_pairs':
    I=[cs.index(i) for i,t in pairs];J=[cs.index(t) for i,t in pairs]
    z=net.encode(dict(visual=x[range(n),I],proprio=h),u)
    with torch.no_grad():y=net.encode(dict(visual=x[range(n),J],proprio=h),u)[:,1:,0,:394]
    Z=z[:,:3,0];f=net.predictor(Z)[...,:394]
    visual=Z[...,:384];vis=visual if skip=='ON' else visual.detach()
    pred=f+torch.cat([vis,Z[...,384:394]],-1)
    loss=(pred-y).square().mean()
    observed=z[...,:384]
    assert len(torch.unique(s,dim=0))==32
    aux=.1*inv(observed,u)+.01*g['sigreg'](observed,generator=torch.Generator().manual_seed(0 if label=="source" else 11))
   else:
    z=torch.stack([net.encode(dict(visual=x[:n,i],proprio=h[:n]),u[:n]) for i in range(3)])
    Z=z[:,:,:3,0];y=z[:,:,1:,0,:394].detach();fs=[]
    for i in range(3):
     torch.manual_seed(8192+j);fs.append(net.predictor(Z[i])[...,:394])
    vis=Z[...,:384] if skip=='ON' else Z[...,:384].detach()
    pred=torch.stack(fs)+torch.cat([vis,Z[...,384:394]],-1)
    mask=torch.eye(3,dtype=torch.bool)
    loss=(pred[:,None]-y[None,:]).square()[mask if regime=='S' else ~mask].mean()
    aux=sum(.1*inv(zz[...,:384],u[:n])+.01*g['sigreg'](zz[...,:384],generator=torch.Generator().manual_seed(0 if label=="source" else 11)) for zz in z)/3
   if skip=='ON':old=pred.detach().clone();oldaux=float(aux.detach())
   else:assert torch.equal(old,pred) and oldaux==float(aux.detach())
   grads[key]=grad(loss+aux,retain=False)
   del pred,loss,aux,z,Z
   print(j,kind,key,flush=True)
 for optimizer in ['Adam','SGD_equal_norm']:
  vals={}
  for key,raw in grads.items():
   net.load_state_dict(initial);opt=torch.optim.Adam(params,lr=1e-5)
   if optimizer=='Adam':
    if label!='source':opt.load_state_dict(copy.deepcopy(ck['opt'][0]))
    pos=0
    for p in params:
     p.grad=raw[pos:pos+p.numel()].reshape_as(p);pos+=p.numel()
    opt.step();d=vec(params).detach().clone()-theta;steps[key]=norm(d)
   else:
    d=-raw*(steps[key]/norm(raw))
    with torch.no_grad():vector_to_parameters(theta+d,params)
   r=dict(delta_norm=norm(d),grad_norm=norm(raw))
   for name,X,V0,G in [('probe',probe,pv,pg),('local4',local,lv,lg)]:
    with torch.no_grad():post=geo(X)
    for idx,k in enumerate(['app','state']):
     s=name+'_'+k
     r[s+'_dot']=dot(G[idx],d);r[s+'_change']=float(post[idx])-V0[idx]
     r[s+'_relative']=r[s+'_change']/V0[idx];r[s+'_linear_relative']=r[s+'_dot']/V0[idx]
   vals[key]=r
  vals['D']={k:vals['CON'][k]-vals['CSG'][k]-vals['SON'][k]+vals['SSG'][k] for k in r if not k.endswith('norm')}
  for name in ['local4','probe']:
   vals['D'][name+'_selective']=vals['D'][name+'_state_relative']-vals['D'][name+'_app_relative']
  for k,r in vals.items():results.append(dict(batch=j,kind=kind,n=n,checkpoint=label,optimizer=optimizer,condition=k,**r))
 return results
out=[]
for j,kind in ([(11,'balanced')] if label!='source' else [(0,'balanced'),(0,'native_pairs'),(1,'native_pairs'),(2,'native_pairs'),(1,'balanced')]):
 k=D/f'adam{j}{kind}.json' if label=='source' else D/f'adam_{label}_pilot.json'
 if not k.exists():save(k,compute(j,kind))
 out+=read(k);write('adam.csv' if label=='source' else f'adam_{label}_pilot.csv',out)
