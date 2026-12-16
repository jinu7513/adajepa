from cache4 import *
import torch,resource
torch.set_grad_enabled(False)
m=sys.argv[1];assert m in ('C7','S7','D7')
assert read(F/'profile.json')['candidates']==32
net,tr=model(m);ref=source(m)
for j in range(15):
 k=K/f'scenes{j}.npz'
 until=time.time()+1800
 while not k.with_suffix('.json').exists() and time.time()<until:time.sleep(5)
 assert sha(k)==read(k.with_suffix('.json'))['hash']
 b,meta=original(j);sig=ident([sha(__file__),sha(F/'cache4.py'),sha(k),sha(cp(m)),meta['bank_sha256']])
 p=K/f'{m}_{j}.npz'
 if p.exists() and p.with_suffix('.json').exists() and read(p.with_suffix('.json'))['input']==sig:continue
 d=dict(np.load(k));start=time.time();a=[]
 for c in range(7):
  if c<2:
   y,z=ref[f'1_{j}_{c}'][1:]
   if j==0:np.testing.assert_allclose([y,z],predict(net,tr,b,d['h'][:,c],d['f'][:,c]),atol=.002)
  else:y,z=predict(net,tr,b,d['h'][:,c],d['f'][:,c])
  a.append([y,z])
 npz(p,z=np.array(a))
 save(p.with_suffix('.json'),dict(input=sig,hash=sha(p),seconds=time.time()-start,peak_kib=resource.getrusage(0).ru_maxrss))
 print(m,j,time.time()-start,flush=True)
