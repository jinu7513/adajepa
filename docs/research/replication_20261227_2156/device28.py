"""Paired cuDNN flag test, launched inside the existing GPU 0 reservation."""
from replay28 import *
def run(m,i,j,c):
 net,tr=load(m,i);net.cuda()
 assert not torch.is_autocast_enabled() and torch.backends.cuda.matmul.allow_tf32 is False
 b=d.base(j);a=actions(b).cuda()
 q=np.load(H/f'scene{j}.npz')
 def obs(x,s):return {k:v.cuda() for k,v in tensor_obs(x,s,tr).items()}
 h=obs(q['h'][None,:,c],b['history_states'][:1]);end=obs(q['f'][:,c,None],b['end'][:,None]);goal=obs(q['goal'][c][None,None],b['goal_state'][None,None])
 assert torch.equal(end['visual'],obs(b['future'][:,c,None],b['end'][:,None])['visual'])
 ref=np.load(d.cache(m,i));target=ref[f'1_{j}_{c}'][1:]
 def infer(flag):
  torch.backends.cudnn.allow_tf32=flag
  layers={};hooks=[]
  for key,mod in net.encoder.named_modules():
   if isinstance(mod,torch.nn.Conv2d):
    def capture(layer,args,y,name=key):layers[name]=y.detach().clone()
    hooks.append(mod.register_forward_hook(capture))
  y=net.encode(end,torch.zeros(32,1,10,device='cuda'))[:,0,0,:394]
  for hook in hooks:hook.remove()
  x=net.encode(h,a[:1])[:,:,0,:394].expand(32,-1,-1)
  p=net.predict(torch.cat([x,net.encode_act(a)],-1)[:,:,None])[:,-1,0,:394]
  g=net.encode(goal,torch.zeros(1,1,10,device='cuda'))[0,0,0,:394]
  return torch.stack([y,p]).cpu().numpy(),g.cpu().numpy(),layers
 off,g0,x0=infer(False);on,g1,x1=infer(True)
 delta={k:float((x0[k]-x1[k]).abs().max()) for k in x0}
 assert len(delta)==15
 key=next((k for k,v in delta.items() if v>0),None)
 mx=lambda x,y:float(abs(x-y).max())
 return dict(model=m,seed=i,start=j,color=c,first=key,first_max=delta.get(key),endpoint_change=mx(off[0],on[0]),prediction_change=mx(off[1],on[1]),goal_change=mx(g0,g1),off_vs_H1=mx(off,target),on_vs_H1=mx(on,target),off_goal=mx(g0,ref[f'goal{j}_{c}'][0]),on_goal=mx(g1,ref[f'goal{j}_{c}'][0]),**delta)
if __name__=='__main__':
 lockplan();assert os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1'
 a=[]
 for t in rows(M/'backend_probes.csv'):
  m=t['model'];i=int(t['seed'])
  assert sha(path(m,i)/'checkpoints/model_5.pth')==t['checkpoint'] and sha(d.cache(m,i))==t['reference']
  a.append(run(m,i,int(t['start']),int(t['color'])))
  print(m,i,a[-1]['first'],a[-1]['off_vs_H1'],a[-1]['on_vs_H1'],flush=True)
 write(M/'device_toggle.csv',a)
 save(M/'device_toggle.json',dict(time=stamp(),torch=torch.__version__,cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),autocast=False,matmul_tf32=False,batch=32,code=sha(__file__)))
