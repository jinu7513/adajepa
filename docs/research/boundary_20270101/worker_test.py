from core01 import *
from paint import *
from env.venv import SubprocVectorEnv
from PIL import Image
import tempfile,gym
mode=sys.argv[1];install(mode)
v=pickle.load(open(ev.base.TARGETS,'rb'))['segments'][ev.tasks[0]['segment_index']]
s=np.r_[v['states'][0],[0.,0.]].astype('float32')[None]
u=np.asarray(v['actions'],dtype='float32')/100
with tempfile.TemporaryDirectory(dir=temp) as td:
 os.environ['TRACE01']=td
 env=SubprocVectorEnv([lambda:gym.make('pushobj',color=colors[mode])])
 try:
  env.update_env([dict(shape=v['shape'])])
  x,y=env.rollout([1],s,u[None])
  assert imagehash(x['visual'][0,-1])==read(specfile:=jdir/'registration.json')['tests'][mode]['images'][1]
  for t in [25,50,75]:
   x,y=env.rollout([1],s,np.resize(u,(1,t,2)))
   assert np.array_equal(x['visual'][0,t],np.array(Image.open(jdir/f'{mode}_{t}.png')))
  assert ident(y[0].tolist())==read(specfile)['tests'][mode]['states']
  a=list(map(json.loads,(Path(td)/'1.jsonl').read_text().splitlines()))
  assert [t[0] for t in a]==[25,26,30,50,75] and all(t[2]>0 for t in a)
  save(jdir/(mode+'_check.json'),dict(times_rgb_pixelcounts=a,state=ident(y[0].tolist())))
 finally:env.close()
