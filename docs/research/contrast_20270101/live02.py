from core02 import *
from stroke02 import *
from env.venv import SubprocVectorEnv
import gym
v=pickle.load(open(ev.base.TARGETS,'rb'))['segments'][ev.tasks[0]['segment_index']]
s=np.r_[v['states'][0],[0.,0.]].astype('float32')[None]
u=np.asarray(v['actions'],dtype='float32')/100
traces=[];audit={}
for mode,col in [('Red','Red'),*paints.items()]:
 DrawOptions.draw_fat_segment=black if mode=='redBlack' else original
 expected=read(home/'images.json')['Red'] if mode=='Red' else read(here02/'images.json')[mode]
 env=SubprocVectorEnv([lambda:gym.make('pushobj',color=col)])
 try:
  env.update_env([dict(shape=v['shape'])])
  x,y=env.rollout([1],s,u[None])
  assert [imagehash(x['visual'][0,n]) for n in [0,-1]]==expected[:2]
  x,y=env.rollout([1],s,np.resize(u,(1,75,2)))
  assert ident(y[0].tolist())==read(jdir/'registration.json')['tests']['jump']['states']
  traces.append(x['visual'][0].copy())
  audit[mode]=dict(rgb=[imagehash(x['visual'][0,t]) for t in [0,25,50,75]],physical=ident(y[0].tolist()))
 finally:env.close()
red,rim,yellow=traces
mask=(yellow!=red).any(-1)
assert (rim<=red).all() and np.array_equal(rim[~mask],red[~mask])
assert (rim==0).all(-1).any((1,2)).all() and (yellow==[230,230,57]).all(-1).any((1,2)).all()
save(here02/'live.json',audit)
