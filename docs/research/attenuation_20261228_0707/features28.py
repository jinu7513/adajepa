from common import *
import torch,cv2,pygame
from scripts.transition_geometry.counterfactual import ContactEnv,tensor_obs
import features as f
cv2.setNumThreads(1);torch.set_grad_enabled(False);torch.set_num_threads(1)
def render():
 r=locked()
 rgb=[(119,136,153),(255,0,0)]+[tuple(bytes.fromhex(x['hex'][1:])) for x in rows(X/'colors.csv')]
 states=[];frames=[];times=[]
 for t in train:
  assert sha(t)==r['pins'][str(t)]
  b=dict(np.load(t));a=b['contact'].reshape(20,5).sum(1)
  u=2+np.argmax(np.convolve(a[2:19],np.ones(3),'valid'))
  sel=np.arange(u,u+4)*5;times.append(sel)
  env=ContactEnv(with_velocity=True);env.pair_contacts=0;env.pair_impulse=0.
  _,s=env.prepare(10000+int(b['episode']),b['states'][0])
  for j in range(sel[-1]+1):
   if j in sel:
    v=b["states"][j];env.agent.position=tuple(v[:2]);env.agent.velocity=tuple(v[5:]);env.block.angle=float(v[4]);env.block.position=tuple(v[2:4]);s=env._get_obs()
    np.testing.assert_array_equal(s,b['states'][j])
    for body in (env.agent,env.block):env.space.reindex_shapes_for_body(body)
    for shape in env.agent.shapes:assert np.linalg.norm(np.array(shape.bb.center())-s[:2])<1e-4
    states.append(s.copy());imgs=[]
    for color in rgb:
     for sh in env.block.shapes:sh.color=pygame.Color(*color)
     imgs.append(env._render_frame('rgb_array').copy())
    frames.append(np.stack(imgs))
  env.close()
 for j in range(15):
  with np.load(H/f'scene{j}.npz') as z:frames.append(z['h'][-1,sc])
  states.append(banks(j)['start'][0])
 for j,img in enumerate(frames[:192]):
  rc=np.where((img[0]==[65,105,225]).all(-1))
  if len(rc[0]):assert np.linalg.norm(np.mean(rc,axis=1)[::-1]*512/224-states[j][:2])<20
 assert all(not np.array_equal(frames[j][0],frames[j-1][0]) for j in range(1,192) if j%4 and np.linalg.norm(states[j][:2]-states[j-1][:2])>5)
 np.save(cache/'frames.npy',np.stack(frames));np.save(cache/'states.npy',states);np.save(cache/'times.npy',times)
 print('frames',len(frames))
def encode(n):
 r=locked();m,i=fits[n//2];k=n%2
 cfg=f.a.OmegaConf.load(path(m,i)/'hydra.yaml')
 assert sha(cp(m,i))==r['pins'][str(cp(m,i))]
 net=f.a.load_model(cp(m,i),cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval()
 tr=f.a.hydra.utils.instantiate(cfg.env.dataset.transform)
 def enc(x,y):
  return torch.cat([net.encode(tensor_obs(q[:,None],s[:,None],tr),torch.zeros(len(q),1,10))[:,0,0,:384] for q,s in zip(np.array_split(x,np.arange(8,len(x),8)),np.array_split(y,np.arange(8,len(x),8)))]).numpy()
 with np.load(H/'scene0.npz') as z:x=z['f'][:,sc[k]]
 a=enc(x,banks(0)['end']);b=loadpanel(m,i,0)[0][k,0,:,:384]
 np.testing.assert_allclose(a,b,rtol=1e-7,atol=.002)
 print('matched',np.abs(a-b).max())
 frames=np.load(cache/'frames.npy',mmap_mode='r');s=np.load(cache/'states.npy')
 for c in range(k,18,2):
  z=enc(frames[:,c],s);assert z.shape==(207,384) and np.isfinite(z).all()
  pack(cache/f'{m}_{i}_{c}.npz',z=z,parity=np.abs(a-b).max(),checkpoint=r['pins'][str(cp(m,i))])
  print(stamp(),m,i,c)
if __name__=='__main__':
 if sys.argv[1]=='render':render()
 else:encode(int(sys.argv[1]))
