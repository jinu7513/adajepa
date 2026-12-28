from study import *
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def render():
 from env.pusht.pusht_wrapper import PushTWrapper
 import cv2,pygame
 from PIL import Image,ImageDraw,ImageFont
 cv2.setNumThreads(1)
 colors={'Default':'LightSlateGray','Red':'Red',**palette}
 envs=[PushTWrapper(color=c) for c in colors.values()]
 ref=[pickle.load(open(Path(refs['S7',0,c]['source'])/'plan_targets.pkl','rb')) for c in p.colors]
 seg=pickle.load(open(ev.base.TARGETS,'rb'))['segments']
 sheet=Image.new('RGB',(6*224,518),'white');draw=ImageDraw.Draw(sheet);font=ImageFont.truetype('DejaVuSans.ttf',16)
 dig={str(k):[] for k in colors}
 for j,t in enumerate(ev.tasks):
  v=seg[t['segment_index']];s=np.r_[v['states'][0],[0.,0.]].astype('float32')
  for e in envs:e.update_env(dict(shape=v['shape']))
  steps=np.asarray(v['actions'],dtype='float32')/100
  for b,a in enumerate([None,*steps]):
   obs=[];states=[]
   for e in envs:
    if b==0:o,x=e.prepare(t['rollout_and_planner_seed'],s.copy());r=d=n=0
    else:
     o,r,d,info=e.step(a.copy());x=info['state'];n=info['n_contacts']
    obs.append(o);states.append(np.r_[x,o['proprio'],n,r,d,e.block.velocity,e.block.angular_velocity])
   assert np.allclose(states,states[0],atol=1e-6,rtol=1e-5) and np.all(np.delete(states,-5,axis=1)==np.delete(states[0],-5)) and len(set(tuple(e.goal_color) for e in envs))==1,(j,b,np.array(states)-states[0],[e.goal_color for e in envs])
   if b not in (0,len(steps)) and (j or b!=1):continue
   key='obs_0' if not b else 'obs_g'
   for l,(k,c) in enumerate(colors.items()):
    im=obs[l]['visual'];rgb=tuple(pygame.Color(c))[:3]
    assert (im==rgb).all(-1).any(),(k,j,b)
    if b!=1:
     if l<2:assert np.array_equal(im,ref[l][key]['visual'][j,0]),(j,k,key)
     dig[str(k)].append(digest(im))
    if j:continue
    e=envs[l];e.render_size=512;raw=e.render('rgb_array');e.render_size=224
    mask=np.zeros((512,512),np.uint8)
    for shape in e.block.shapes:
     pts=np.array([pygame.math.Vector2(*e.block.local_to_world(v)) for v in shape.get_vertices()])
     cv2.fillPoly(mask,[np.rint(pts).astype('int32')],1)
    assert ((raw==rgb).all(-1)&(mask==1)).any()
    if not l:base=raw
    assert not ((raw!=base).any(-1)&(cv2.dilate(mask,np.ones((7,7),np.uint8))==0)).any()
    if b!=1:
     y=259*int(b>0)
     draw.text((224*l+6,y+6),('Goal ' if b else 'Start ')+(str(k) if l<2 else f'ID {k} {c}'),font=font,fill='black')
     sheet.paste(Image.fromarray(im),(224*l,y+30))
  print(j)
 sheet.save(home/'contact.png')
 save(home/'images.json',dig)
if __name__=='__main__':render()
