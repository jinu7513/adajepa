from env5 import *
import copy
check()
sys.path.insert(0,str(F))
import instrument as obs,torch
from identity import vec,dot,norm
g=obs.prior();torch.set_num_threads(1)
base,head,optim=g['make']('C7')
def probe(net):
 x=obs.probe()[:,:3].transpose(1,2)
 z=net.encoder(net.encoder_transform(x.flatten(0,2))).reshape(8,3,3,384).double()
 u=z.mean(1)
 return [(z-u[:,None]).square().sum(-1).mean(),(u-u.mean((0,1))).square().sum(-1).mean()]
def run(tag,step,path):
 target=H/f'full_{tag}_{step}.json'
 sig=ident([sha(__file__),sha(path),sha(U/'adam3.py')])
 if target.exists() and read(target)['sig']==sig and read(target).get('complete'):return
 ck=torch.load(path,map_location='cpu',weights_only=False)
 if 'net' not in ck:
  names=['encoder_optimizer','predictor_optimizer','action_encoder_optimizer','factorial_inverse_optimizer']
  if any(k not in ck for k in names+['factorial_inverse_head']):save(target,dict(sig=sig,missing='incomplete optimizer or inverse state'));return
  assert ck['optimizer_steps']==step
  for k in ['encoder','action_encoder','proprio_encoder','predictor']:getattr(base,k).load_state_dict(ck[k].state_dict())
  head.load_state_dict(ck['factorial_inverse_head'].state_dict());states=[ck[k] for k in names]
 else:
  assert ck['step']==step
  base.load_state_dict(ck['net']);head.load_state_dict(ck['inv']);states=ck['opt']
 assert len(states)==4
 for op,state in zip(optim,states):
  op.load_state_dict(copy.deepcopy(state))
  assert all(int(o['step'])==step for o in op.state.values())
 del ck
 params=list(base.encoder.parameters());theta=vec(params).detach().clone();pv=probe(base)
 pg=[vec(torch.autograd.grad(v,params,retain_graph=True)).detach() for v in pv]
 out=[]
 for kind,j in [('balanced',0),('native_pairs',0),('balanced',1)]:
  for regime in 'CS':
   for skip in ['ON','SG']:
    net,inv,opts=copy.deepcopy((base,head,optim))
    assert next(net.encoder.parameters()) is opts[0].param_groups[0]['params'][0]
    for op in opts:op.zero_grad()
    x,h,u,s,a,b=g['batch'](j);ds=g['data'];cs=g['colors'];n=32 if kind=='native_pairs' else 4
    ds.color_pair_mode='same_window_random' if regime=='S' else 'cross_window_random'
    pairs=[ds.pair_for(i,t) for i,t in zip(a,b)]
    label='source'
    lossfn=(U/'adam3.py').read_text().split('   key=regime+skip\n')[1].split('   if skip==')[0]
    import textwrap
    context={**globals(),**locals()};exec(textwrap.dedent(lossfn).replace('0 if label=="source" else 11','step'),context)
    pred=context['pred'];loss=context['loss']+context['aux'];loss.backward()
    pg0=vec([p.grad for p in net.predictor.parameters() if p.grad is not None]).detach()
    if skip=='ON':old=pred.detach().clone();oldpg=pg0.clone()
    else:assert torch.equal(pred,old) and torch.equal(pg0,oldpg)
    for op in opts:op.step()
    with torch.no_grad():
     delta=vec(net.encoder.parameters())-theta;after=probe(net)
     out.append(dict(model=tag,step=step,batch=j,kind=kind,regime=regime,skip=skip,update=norm(delta),app_linear=dot(pg[0],delta),state_linear=dot(pg[1],delta),app_change=float(after[0]-pv[0]),state_change=float(after[1]-pv[1]),predictor_check=True))
    del context,net,inv,opts,loss,pred
    print(tag,step,kind,j,regime,skip)
  save(target,dict(sig=sig,results=out,complete=len(out)==12))
for t in [0,100,300,1000,3000,61929,185787,309645]:
 for tag in ['C7-ref','C7-SG','S7-SG','S7-ref']:
  p=K/'observations'/tag/f'{t}.pt' if t<61929 else K/'retained'/tag/f'model_{t//61929}.pth'
  if p.exists() and (t or tag=='C7-ref'):run(tag,t,p)
