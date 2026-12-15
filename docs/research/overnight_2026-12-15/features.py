from common15 import *
import gate,torch
from scripts.robustness_suite import analyse as a
from scripts.transition_geometry.counterfactual import tensor_obs,validate_bank_arrays
torch.set_grad_enabled(False);torch.set_num_threads(1)
bank=B/'transition_geometry_followup/20261201_v2/full_h1/bank'
colors=['default','redBlock']
def encode(m,i,device='cpu'):
 t=time.time();p=Z/f'{m}_{i}.npz';cfg=a.OmegaConf.load(folder(m,i)/'hydra.yaml')
 h=sha(cp(m,i))
 if p.exists() and read(p.with_suffix('.json'))['checkpoint']==h and read(p.with_suffix('.json'))['cache']==sha(p):return
 if (folder(m,i)/'selection.json').exists():assert h==read(folder(m,i)/'selection.json')['checkpoint_metrics']['5']['sha256']
 model=a.load_model(cp(m,i),cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval().to(device)
 tr=a.hydra.utils.instantiate(cfg.env.dataset.transform)
 out={}
 if not gate.cache(m,i,'train')[0].exists() or m=='S0':
  for split,c in [('train','default'),('val','default'),('val','redBlock')]:
   ts=[dict(np.load(v)) for v in sorted(a.REPLAYS.glob(split+'_*.npz'))]
   z=torch.cat([a.encode(model,tr,r,c,device)['z'] for r in ts])
   if split=='train':out['tr']=z[:,2:20,0,:384].flatten(0,1).cpu().numpy();continue
   x=torch.stack([z[:,k-2:k+1] for k in range(2,20)],1).flatten(0,1)
   if c=='default':aux=x[...,384:]
   else:assert torch.equal(aux,x[...,384:])
   out['ep']=np.repeat([int(r['episode']) for r in ts],18)
   out[c]=torch.stack([x[:,-1,0,:384],z[:,3:,0,:384].flatten(0,1),model.predict(x)[:,-1,0,:384]]).cpu().numpy()
 def enc(im,s,act):
  obs={k:v.to(device) for k,v in tensor_obs(im,s,tr).items()}
  return model.encode(obs,act)[:,:,0]
 for j in range(15):
  f=bank/f'start_{j:03}.npz';assert sha(f)==read(f.with_suffix('.json'))['bank_sha256']
  b=dict(np.load(f));validate_bank_arrays(b,32,1)
  assert len(np.unique(b['actions'],axis=0))==32
  raw=np.concatenate([np.broadcast_to(b['history_actions'],(32,2,10)),b['actions'].reshape(32,1,10)],1)
  act=((torch.tensor(raw,dtype=torch.float32).reshape(32,-1,2)-a.ACTION_MEAN)/a.ACTION_STD).reshape(32,3,10).to(device)
  for k in range(2):
   x=enc(b['history'][:1,:,k],b['history_states'][:1],act[:1])[:,:,:394].expand(32,-1,-1)
   xx=torch.cat([x,model.encode_act(act)],-1)
   pred=model.predict(xx[:,:,None,:])[:,-1,0,:394]
   y=enc(b['future'][:,k,None],b['end'][:,None],torch.zeros(32,1,10,device=device))[:,0,:394]
   goal=enc(b['goal_image'][k][None,None],b['goal_state'][None,None],torch.zeros(1,1,10,device=device))[0,0,:394]
   if k==0:aux=xx[:,:,384:]
   else:assert torch.equal(aux,xx[:,:,384:])
   out[f'1_{j}_{k}']=torch.stack([x[:,2],y,pred]).cpu().numpy()
   out[f'goal{j}_{k}']=goal[None].cpu().numpy()
 tmp=p.with_suffix('.tmp.npz');np.savez(tmp,**out);tmp.replace(p)
 save(p.with_suffix('.json'),dict(checkpoint=h,cache=sha(p),seconds=time.time()-t))
 print(m,i,round(time.time()-t,2),flush=True)
if __name__=='__main__':
 for m,i in ([('S0',0),('C0',0),('D0',0)]+[(m,0) for m in gate.primary if m[1]!='7']+[(a+str(k),0) for k in range(1,4) for a in 'DC']+[('D0',1),('D0',2)] if len(sys.argv)==1 else [(sys.argv[1],int(sys.argv[2]))]):
  encode(m,i,'cuda' if os.getenv('CUDA_VISIBLE_DEVICES') else 'cpu')
