from core01 import *
from paint import *
from PIL import Image
mode=sys.argv[1];k=modes[mode]
a=sample('S7',0,mode);b=sample('S7',0,'rim8' if k==12 else 'rim12')
assert visual(a)==read(home/'images.json')[str(k)]
seg=pickle.load(open(ev.base.TARGETS,'rb'))['segments']
install(mode)
hashes=[];test=[]
for j,t in enumerate(ev.tasks):
 v=seg[t['segment_index']];s=np.r_[v['states'][0],[0.,0.]].astype('float32')
 e=PushTWrapper(color=colors[mode]);e.update_env(dict(shape=v['shape']))
 u=np.asarray(v['actions'],dtype='float32')/100
 seed=t['rollout_and_planner_seed']
 x,y=e.rollout(seed,s,u)
 for n,slot in [(0,'obs_0'),(-1,'obs_g')]:
  im=x['visual'][n];old=a[slot]['visual'][j,0]
  assert np.array_equal(y[n],a['state_0' if n==0 else 'state_g'][j])
  if mode.startswith('rim'):
   mask=(old!=b[slot]['visual'][j,0]).any(-1)
   assert (im==0).all(-1).any() and not (im!=old).any(-1)[~mask].any()
   assert (im<=old).all()
  else:assert np.array_equal(im,old)
  hashes.append(imagehash(im))
  if not j:Image.fromarray(im).save(jdir/f'{mode}_{slot}.png')
 if j==0:
  act=np.resize(u,(75,2));z,st=e.rollout(seed,s,act)
  short,ss=e.rollout(seed,s,act[:50])
  assert np.array_equal(st[:51],ss) and np.array_equal(short['visual'],z['visual'][:51])
  if not mode.startswith('rim'):
   for n in [0,25,26,30,50,75]:
    assert (z['visual'][n]==rgb(mode,n)).all(-1).any(),n
    Image.fromarray(z['visual'][n]).save(jdir/f'{mode}_{n}.png')
  test=st.tolist()
 e.close()
save(temp/(mode+'.json'),dict(images=hashes,states=ident(test),paint=sha(jdir/'paint.py')))
