from core02 import *
from stroke02 import *
import scenes as sc,cache4 as lib,pygame
from scripts.transition_geometry.counterfactual import ContactEnv
from PIL import Image
def frame(e,k,stroke=False):
 DrawOptions.draw_fat_segment=black if stroke else original
 try:
  for shape in e.block.shapes:shape.color=pygame.Color(k)
  return e._render_frame('rgb_array').copy()
 finally:DrawOptions.draw_fat_segment=original
def bank02(j):
 b,r=lib.original(j);trace=dict(np.load(r['source']));assert sha(r['source'])==r['source_sha256']
 def render(e):
  shapes=list(e.block.shapes);old=[v.color for v in shapes]
  try:return np.stack([frame(e,'Red'),frame(e,'Red',True),frame(e,paints['yellow'])])
  finally:
   for v,c in zip(shapes,old):v.color=c
 sc.g['render_pair']=render
 future=[]
 for i,u in enumerate(b['actions']):
  sc.g['keep']=i==0
  a=sc.g['branch'](trace,r['origin_control'],u,r['seed'])
  np.testing.assert_array_equal(a['full_start'],b['full_start'][0])
  np.testing.assert_array_equal(a['end'],b['end'][i])
  if not i:h=a['history']
  future.append(a['future'])
 z=H/f'scene{j}.npz';assert sha(z)==read(z.with_suffix('.json'))['hash']
 q=np.load(z);y=np.stack(future)
 for t,k in [(h,'h'),(y,'f')]:
  assert np.array_equal(t[:,[0,2]],q[k][:,[1,18]])
  assert (t[:,1]<=t[:,0]).all() and (t[:,1]==0).all(-1).any((1,2)).all()
 pack(cache02/f'red{j}.npz',h=h[:,1],y=y[:,1])
def training():
 base=W/'attenuation_0707';x=np.load(base/'frames.npy',mmap_mode='r')
 states=np.load(base/'states.npy');files=sorted((B/'C7/contact_diagnostics/replays').glob('train_*.npz'))
 imgs=[]
 for i,f in enumerate(files):
  b=dict(np.load(f));e=ContactEnv(with_velocity=True);e.pair_contacts=0;e.pair_impulse=0.
  e.prepare(10000+int(b['episode']),b['states'][0])
  for j in range(i*4,i*4+4):
   v=states[j];e.agent.position=tuple(v[:2]);e.agent.velocity=tuple(v[5:]);e.block.angle=float(v[4]);e.block.position=tuple(v[2:4])
   for body in (e.agent,e.block):e.space.reindex_shapes_for_body(body)
   rgb=[]
   for col,idx in [('Red',1),(palette[12],14),(palette[8],10)]:
    assert np.array_equal(frame(e,col),x[j,idx])
    rgb.append(frame(e,col,True))
   imgs.append(rgb)
  e.close()
 assert len(imgs)==192
 np.save(cache02/'train.npy',np.array(imgs))
def deploy():
 from env.pusht.pusht_wrapper import PushTWrapper
 seg=pickle.load(open(ev.base.TARGETS,'rb'))['segments']
 tests={}
 for mode,col in paints.items():
  hashes=[]
  ref=sample('S7',0,'rim12')
  native=pickle.load(open(Path(refs['S7',0,'redBlock']['source'])/'plan_targets.pkl','rb'))
  DrawOptions.draw_fat_segment=black if mode=='redBlack' else original
  for j,t in enumerate(ev.tasks):
   v=seg[t['segment_index']];s=np.r_[v['states'][0],[0.,0.]].astype('float32')
   e=PushTWrapper(color=col);e.update_env(dict(shape=v['shape']))
   x,y=e.rollout(t['rollout_and_planner_seed'],s,np.asarray(v['actions'],dtype='float32')/100)
   for n,slot,key in [(0,'obs_0','state_0'),(-1,'obs_g','state_g')]:
    im=x['visual'][n];old=native[slot]['visual'][j,0]
    assert np.array_equal(y[n],native[key][j])
    mask=(old!=ref[slot]['visual'][j,0]).any(-1)
    assert not (im!=old).any(-1)[~mask].any()
    if mode=='redBlack':assert (im<=old).all() and (im==0).all(-1).any()
    else:assert (im==[230,230,57]).all(-1).any()
    hashes.append(imagehash(im))
    if not j:
     Image.fromarray(im).save(here02/f'{mode}_{slot}.png')
     Image.fromarray(old).save(here02/f'Red_{slot}.png')
   e.close()
  tests[mode]=hashes
 save(here02/'images.json',tests)
if __name__=='__main__':
 if sys.argv[1]=='deploy':deploy()
 elif sys.argv[1]=='train':training()
 else:
  for j in range(int(sys.argv[1]),15,4):bank02(j)
