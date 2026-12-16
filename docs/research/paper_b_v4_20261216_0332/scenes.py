from cache4 import *
import inspect,pygame
from scripts.transition_geometry import counterfactual as cf
import cv2
cv2.setNumThreads(1)
colors={k:v['rgb'] for k,v in read('color_controls.json')['paints'].items()}
conditions=[('default','agent'),('red','agent'),('violet','agent'),('default','alt'),('red','alt'),('violet','alt'),('novel','agent')]
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def render(env):
 global label
 A=next(iter(env.agent.shapes));bs=list(env.block.shapes);old=[p.color for p in [A]+bs]
 assert tuple(A.color)[:3]==tuple(colors['agent'])
 state=lambda:np.array([*env.agent.position,*env.agent.velocity,env.agent.angle,env.agent.angular_velocity,*env.block.position,*env.block.velocity,env.block.angle,env.block.angular_velocity])
 s=state()
 def frame(b,a):
  A.color=pygame.Color(*a)
  for p in bs:p.color=pygame.Color(*b)
  return env._render_frame('rgb_array').copy()
 try:
  frames=np.stack([frame(colors[b],colors[a]) for b,a in conditions])
  black=frame(colors['default'],(0,0,0));white=frame(colors['default'],(255,255,255))
  mask=np.any(black!=white,axis=2)
  for i in range(3):assert np.array_equal(frames[i][~mask],frames[i+3][~mask])
  n=len(mask);scale=n/env.window_size
  y,x=np.ogrid[:n,:n];circle=(x+.5-s[0]*scale)**2+(y+.5-s[1]*scale)**2
  assert not np.any(mask & (circle>(A.radius*scale+3)**2))
  overlap=min(q.point_query(env.agent.position).distance for q in bs)<A.radius
  core=circle<max(0,A.radius*scale-2)**2
  occ=np.count_nonzero(core&~mask)
  label=dict(distance=float(np.linalg.norm(s[:2]-s[6:8])),overlap=int(overlap),occluded=int(occ>0),missing_core=int(occ),mask=int(mask.sum()),goal=list(env.goal_color)[:3],size=n,world=env.window_size)
 finally:
  for p,c in zip([A]+bs,old):p.color=c
 assert np.array_equal(state(),s)
 return frames
src=inspect.getsource(cf.branch).replace('history.append(render_pair(env))','history.append(render_pair(env) if keep else None)')
g=vars(cf).copy();g.update(render_pair=render);exec(src,g)
if __name__=='__main__':
 for j in range(15):
  p=K/f'scenes{j}.npz';b,r=original(j)
  sig=ident([sha(__file__),sha(F/'color_controls.json'),r['bank_sha256'],sha(cf.__file__)])
  if p.exists() and p.with_suffix('.json').exists() and read(p.with_suffix('.json'))['input']==sig:continue
  assert sha(r['source'])==r['source_sha256']
  trace=dict(np.load(r['source']));t=r['origin_control'];futures=[];labels=[]
  for i,act in enumerate([*b['actions'],trace['actions'][t:t+15]]):
   g['keep']=i==0
   o=g['branch'](trace,t,act,r['seed'])
   np.testing.assert_array_equal(o['full_start'],b['full_start'][0])
   if i==0:
    h=o['history'];np.testing.assert_array_equal(h[:,:2],b['history'][0]);np.testing.assert_array_equal(o['history_states'],b['history_states'][0])
   np.testing.assert_array_equal(o['end'],b['end'][i] if i<32 else b['goal_state'])
   np.testing.assert_array_equal(o['future'][:2],b['future'][i] if i<32 else b['goal_image'])
   if i<32:
    futures.append(o['future']);labels.append(dict(**label,contact=int(o['contact'].any())))
   else:goal=o['future']
  f=np.stack(futures)
  with np.load(D/f'violet{j}.npz') as z:
   np.testing.assert_array_equal(f[:,2],z['future']);np.testing.assert_array_equal(h[:,2],z['history'])
  npz(p,h=h,f=f,goal=goal)
  save(p.with_suffix('.json'),dict(input=sig,hash=sha(p),pixel_hashes=[digest(np.concatenate([h[:,i],f[:,i],goal[i:i+1]])) for i in range(7)],labels=labels))
  print(j,label,flush=True)
