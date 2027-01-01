"""Supplementary D4 and D5 discovery only, no reserved panel jobs."""
from base import *
import replay28 as rp
import multiprocessing as mp
def run(j):
 b=rp.d.base(j);scene=H/f'scene{j}.npz';q=dict(np.load(scene))
 assert sha(scene)==read(scene.with_suffix('.json'))['hash']
 for a,v in [(q['h'][:,:2],b['history'][0]),(q['f'][:,:2],b['future']),(q['goal'][:2],b['goal_image'])]:assert np.array_equal(a,v)
 for m,(net,tr) in nets.items():
  out=store/f'panel_{m}_0_{j}.npz'
  if out.with_suffix('.json').exists():assert read(out.with_suffix('.json'))['hash']==sha(out);continue
  ref=np.load(Z/f'{m}_0.npz');ys=[];gs=[];errors=[]
  for c in [0,1,2,7,8,*range(9,25)]:
   y,g,x=rp.replay(net,tr,b,q,c)
   if c<2:
    errors.extend([float(abs(a-v).max()) for a,v in [(x,ref[f'1_{j}_{c}'][0]),(y,ref[f'1_{j}_{c}'][1:]),(g,ref[f'goal{j}_{c}'][0])]])
    assert max(errors)<=.002,(m,j,errors)
   ys.append(y);gs.append(g)
  pack(out,y=np.array(ys),g=np.array(gs))
  save(out.with_suffix('.json'),dict(hash=sha(out),scene=sha(scene),checkpoint=hashes[m],code=sha(__file__),device='cpu',batch=32,errors=errors))
  print(m,j,max(errors),flush=True)
if __name__=='__main__':
 hashes={m:sha(ck(m,0)) for m in ['D4','D5']}
 for m in hashes:
  r=read(Z/f'{m}_0.json')
  assert r['checkpoint']==hashes[m] and sha(Z/f'{m}_0.npz')==r['cache']
  assert all(t['id']!=m+'_0_panel' for t in read(queue))
 nets={m:rp.load(m,0) for m in hashes}
 with mp.get_context('fork').Pool(15) as pool:pool.map(run,range(15))
