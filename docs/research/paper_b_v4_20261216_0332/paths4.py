from base4 import *
from identity import dot,norm,vec
import torch,resource
import instrument as io
torch.set_num_threads(2)
which=sys.argv[1];g=prior();os.chdir(F);net,inv,opts=g['make']('C7')
net.train()
def flat(l,params):
 return vec([a if a is not None else torch.zeros_like(b) for a,b in zip(torch.autograd.grad(l,params,retain_graph=True,allow_unused=True),params)]).detach()
def geometry(x):
 m=x.mean(1);energy=lambda a:a.double().square().sum(-1).mean()
 return energy(x-m[:,None]),energy(m-m.flatten(0,1).mean(0))
def probe():
 x=io.probe()[:,:3].transpose(1,2)
 return geometry(net.encoder(net.encoder_transform(x.flatten(0,2))).reshape(8,3,3,384))
def run(tag,step,file,pilot):
 start=time.time();sig=ident([sha(__file__),sha(file),sha(F/'instrument.py'),sha(D/'palette_v3.pt'),sha(V/'batch0.pt')])
 path=K/f'path_{tag}_{step}.json'
 if path.exists() and read(path)['input']==sig:return
 ck=torch.load(file,map_location='cpu',weights_only=False);state=None
 if pilot:
  net.load_state_dict(ck['net']);inv.load_state_dict(ck['inv']);state=ck['opt'][0]
 else:
  for k in ['encoder','action_encoder','proprio_encoder','predictor']:getattr(net,k).load_state_dict(ck[k].state_dict())
  if step:
   assert ck['optimizer_steps']==step
   state=ck.get('encoder_optimizer')
   head=ck.get('factorial_inverse_head')
   if head is None:state=None
   else:inv.load_state_dict(head.state_dict())
 if state:assert all(float(x['step'])==step for x in state['state'].values())
 del ck
 ps=list(net.encoder.parameters());theta=vec(ps).detach().clone()
 va,vs=probe();pa,psg=flat(va,ps),flat(vs,ps);pv=[float(v.detach()) for v in [va,vs]];del va,vs
 x,h,u,s,a,b=g['batch'](0);n=4
 z=torch.stack([net.encode(dict(visual=x[:n,i],proprio=h[:n]),u[:n]) for i in range(3)])
 history=z[:,:,:3,0];Y0=z[:,:,1:,0,:394].detach()
 fs=[]
 for i in range(3):
  torch.manual_seed(8192);fs.append(net.predictor(history[i])[...,:394])
 f=torch.stack(fs);v=history[...,:384];y=Y0[...,:384]
 M=torch.eye(3,dtype=torch.bool)
 av=lambda l,c:l[~M if c=='C' else M].mean()
 def visual(pred):return .5*((pred[:,None]-y[None,:]).square().sum(-1))
 def contrast(pred):
  Ls=visual(pred);return flat(av(Ls,'C')-av(Ls,'S'),ps)
 direct=contrast(f[...,:384]);sg=contrast(f[...,:384]+v.detach());on=contrast(f[...,:384]+v)
 G=on-sg;va,vs=geometry(v.transpose(0,1));gv=flat(va,ps);gs=flat(vs,ps)
 c=v-v.mean(0);cn=y-y.mean(0)
 vjp=lambda t:flat((c*t.detach()).sum(-1).mean(),ps)
 B0=vjp(c);R0=vjp(cn-c)
 safe=lambda a,b:a/b if b else None
 report=dict(input=sig,model=tag,step=step,seed=0,training_precision='bf16' if not pilot and step else 'CPU pilot/source',diagnostic='FP32',direct_rel=norm(direct-sg)/max(norm(sg),1e-20),identity_rel=norm(G-1.5*(B0+R0))/max(norm(G),1e-20),rho=safe(norm(R0),norm(B0)),kappa=safe(dot(B0,R0),dot(B0,B0)),future=float(cn.square().sum(-1).mean()),app=float(va.detach()),state=float(vs.detach()),window=ident([a[:n].tolist(),b[:n].tolist(),h[:n].tolist(),u[:n].tolist()]),slots='0,5,10 -> 5,10,15')
 report['J_scale']=safe(norm(G),1.5*math.sqrt(report['future']))
 for name,t in [('G',G),('direct',direct),('SG',sg),('ON',on)]:
  report[name]=norm(t);report[name+'_app']=dot(gv,t);report[name+'_state']=dot(gs,t);report[name+'_cos']=safe(dot(gv,t),norm(t)*norm(gv))
 aux=sum(.1*inv(zz[...,:384],u[:n])+.01*g['sigreg'](zz[...,:384],generator=torch.Generator().manual_seed(step)) for zz in z)/3
 raw={}
 for branch in ['ON','SG']:
  pred=f+torch.cat([v if branch=='ON' else v.detach(),history[...,384:394]],-1)
  loss=(pred[:,None]-Y0[None,:]).square().mean(-1)
  for reg in ['C','S']:raw[reg+branch]=flat(av(loss,reg)+aux,ps)
 report.update(total_C_ON=norm(raw['CON']),G_over_total=safe(norm(G)*2/394,norm(raw['CON'])),mixed_residual=norm((raw['CON']-raw['CSG'])-(raw['SON']-raw['SSG'])-2/394*G))
 report['check']=max(report['direct_rel'],report['identity_rel'])<1e-4
 finite=[]
 if state or step==0:
  import copy
  for name,t in raw.items():
   with torch.no_grad():
    pos=0
    for p in ps:
     sl=slice(pos,pos+p.numel());p.copy_(theta[sl].reshape_as(p));p.grad=t[sl].reshape_as(p);pos+=p.numel()
   opt=torch.optim.Adam(ps,lr=1e-5)
   if state:opt.load_state_dict(copy.deepcopy(state))
   opt.step();delta=vec(ps).detach()-theta
   with torch.no_grad():new=probe()
   finite.append(dict(branch=name,model=tag,step=step,app_dot=dot(pa,delta),state_dot=dot(psg,delta),app_delta=float(new[0])-pv[0],state_delta=float(new[1])-pv[1],app_pre=pv[0],state_pre=pv[1],update=norm(delta)))
  for key in ['app_dot','state_dot','app_delta','state_delta']:
   report[key]=sum(r[key]*k for r,k in zip(finite,[1,-1,-1,1]))
  report['selectivity']=report['state_delta']/pv[1]-report['app_delta']/pv[0]
  report['linear_selectivity']=report['state_dot']/pv[1]-report['app_dot']/pv[0]
 else:report['missing']='No verified moments or inverse state'
 report.update(seconds=time.time()-start,peak_kib=resource.getrusage(0).ru_maxrss,branches=finite)
 save(path,report);print(tag,step,report['direct_rel'],report['identity_rel'],report.get('selectivity'),flush=True)
if which=='source':run('source',0,g['src'],False)
elif which in ('C7','S7'):
 run(which+'pilot',11,V/f'{which}.pt',True)
 for e in [3,5]:run(which,61929*e,folder(which)/f'checkpoints/model_{e}.pth',False)
else:
 assert which in ['C7-SG','S7-SG','C7-ref','S7-ref']
 for p in sorted((K/'observations'/which).glob('*.pt')):
  if read(p.with_suffix('.json'))['archive']==sha(p):run(which,int(p.stem),p,True)
