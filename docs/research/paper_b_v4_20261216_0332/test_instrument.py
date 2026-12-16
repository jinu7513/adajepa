from base4 import *
import instrument as io,torch,copy,resource,skip
from types import SimpleNamespace
g=prior();os.chdir(F)
torch.set_num_threads(2)
net,inv,opts=g['make']('C7');x,h,u,s,e,t=g['batch'](0)
o=dict(visual=x[:2,0],visual_target=x[:2,1],proprio=h[:2])
rng=torch.get_rng_state();initial=copy.deepcopy(net.state_dict())
prefix=K/'smoke';io.K=prefix
def run(log,sg=False):
 skip.install(sg);net.load_state_dict(initial);net.zero_grad();torch.set_rng_state(rng);net.train()
 opt=torch.optim.Adam(net.encoder.parameters(),lr=1e-5);r=[]
 tr=SimpleNamespace(optimizer_steps=0,factorial_inverse_head=inv,encoder_optimizer=opt,predictor_optimizer=opts[1],action_encoder_optimizer=opts[2],factorial_inverse_optimizer=opts[3])
 for j in range(2):
  tr.optimizer_steps=j;net.zero_grad()
  z,_,_,l,c=net(o,u[:2])
  flags=[m.training for m in net.modules()]
  if log:
   io.capture(tr,net,'prefix','before',c,o,u[:2])
   assert flags==[m.training for m in net.modules()]
  l.backward()
  p=ident([io.fingerprint(x.grad) for x in net.predictor.parameters()])
  enc=ident([io.fingerprint(x.grad) for x in net.encoder.parameters()])
  opt.step()
  r.append([io.fingerprint(z),p,enc,ident([io.fingerprint(q) for q in list(net.state_dict().values())+[s for d in opt.state.values() for s in d.values()]+[torch.get_rng_state()]])])
 return r
start=time.time();a=run(False);print('prefix',time.time()-start,resource.getrusage(0).ru_maxrss,flush=True)
prefix=K/'smoke'/str(os.getpid());io.K=prefix
b=run(True);s=run(False,True)
assert a==b and a[0][:2]==s[0][:2] and a[0][2]!=s[0][2]
for j in (0,1):assert read(prefix/f'observations/prefix/{j}.json')['step']==j
save(F/'instrument_test.json',dict(passed=True,observer=sha(F/'instrument.py'),prefix=a,peak_kib=resource.getrusage(0).ru_maxrss,seconds=time.time()-start,device='cpu',trainable='encoder',old=read(Y/'skip_test.json')))
