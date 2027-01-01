from core01 import *
import scenes as sc,cache4 as lib,features as ff,torch
from paint import DrawOptions,orig,rim
torch.set_grad_enabled(False);torch.set_num_threads(1)
def scenes(j):
 f=temp/f'bank{j}.npz'
 b,r=lib.original(j);trace=dict(np.load(r['source']))
 assert sha(r['source'])==r['source_sha256']
 ref=H/f'scene{j}.npz';assert sha(ref)==read(ref.with_suffix('.json'))['hash']
 def render(env):
  shapes=list(env.block.shapes);old=[v.color for v in shapes];images=[]
  try:
   for kind in [orig,rim]:
    DrawOptions.draw_fat_segment=kind
    for k in [12,8]:
     for v in shapes:v.color=sc.pygame.Color(palette[k])
     images.append(env._render_frame('rgb_array').copy())
  finally:
   DrawOptions.draw_fat_segment=orig
   for v,c in zip(shapes,old):v.color=c
  return np.stack(images)
 sc.g['render_pair']=render
 future=[]
 for i,u in enumerate(b['actions']):
  sc.g['keep']=i==0
  a=sc.g['branch'](trace,r['origin_control'],u,r['seed'])
  np.testing.assert_array_equal(a['full_start'],b['full_start'][0])
  np.testing.assert_array_equal(a['end'],b['end'][i])
  if not i:h=a['history']
  future.append(a['future'])
 z=np.load(ref);y=np.stack(future)
 for t,k in [(h,'h'),(y,'f')]:
  assert np.array_equal(t[:,:2],z[k][:,[21,17]])
  assert (t[:,2:]<=t[:,:2]).all() and (t[:,2:]==0).all(-1).any((2,3)).all()
 pack(f,h=h[:,2:],y=y[:,2:])
def evaluate(m,i):
 c=ff.a.OmegaConf.load(path(m,i)/'hydra.yaml')
 assert sha(cp(m,i))==refs[m,i,'redBlock']['checkpoint']
 net=ff.a.load_model(cp(m,i),c,int(c.num_action_repeat),torch.device('cpu')).eval()
 tr=ff.a.hydra.utils.instantiate(c.env.dataset.transform)
 raw=[]
 for j in range(15):
  b,_=lib.original(j);q=np.load(temp/f'bank{j}.npz')
  f=H/f'panel_{m}_{i}_{j}.npz';tag=read(f.with_suffix('.json'))
  assert sha(f)==tag['hash'] and tag['checkpoint']==refs[m,i,'redBlock']['checkpoint']
  z=np.load(f)['y'][...,:384]
  def energy(v):
   a,p=ctr(np.array(v,dtype=float)[...,:384])
   return [sq(x).sum() for x in (a,p,p-a)]
  d,g,_=energy(z[0])
  for l,k in enumerate([12,8]):
   base=energy(z[5+k]);v=energy(lib.predict(net,tr,b,q['h'][:,l],q['y'][:,l]))
   raw.append(dict(model=m,seed=i,color=k,start=j,D=d,G=g,R=base[0],P=base[1],L=base[2],rimR=v[0],rimP=v[1],rimL=v[2]))
 write(temp/f'h1_{m}_{i}.csv',raw)
if __name__=='__main__':
 if sys.argv[1]=='render':
  for j in range(int(sys.argv[2]),15,4):scenes(j)
 else:evaluate(sys.argv[1],int(sys.argv[2]))
