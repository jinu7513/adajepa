"""Exploratory numerical fingerprint. Calibrate on C4 only, then test independent checkpoints."""
from fingerprint28 import *
import itertools
def simulate(pair,patterns):
 m,i=pair;tag=read(root/f'{m}_{i}_probe.json');j,c,k=[tag[t] for t in ['start','color','candidate']]
 net,tr=load(m,i);b=d.base(j)
 x=tensor_obs(b['future'][k:k+1,c,None],b['end'][k:k+1,None],tr)['visual'][:,0]
 x=net.encoder_transform(x)
 target=np.load(O/f'panel_{m}_{i}_{j}.npz')['y'][c,0,k,:384]
 baseline=net.encoder(x).numpy().reshape(-1)
 def layer(t,idx,mask,kind):
  mod=getattr(net.encoder,f'rb{idx+1}')
  def cast(a):
   if kind=='nearest_even':return rounded(a)
   return ((a.view(torch.int32)+4096)& -8192).view(torch.float32)
  def hook(l,a,_):return l._conv_forward(cast(a[0]),cast(l.weight),l.bias)
  hooks=[l.register_forward_hook(hook) for h,l in enumerate([mod.conv1,mod.conv2[0],mod.skip[1]]) if mask&(1<<h)]
  y=mod(t)
  for h in hooks:h.remove()
  return y
 out=[]
 def walk(a,prefix,patterns,kind):
  if len(prefix)==5:
   v=net.encoder.projection(net.encoder.flat(net.encoder.gem(a))).numpy().reshape(-1)
   out.append(dict(model=m,seed=i,mask=''.join(map(str,prefix)),rounding=kind,initial=float(abs(target-baseline).max()),max_abs=float(abs(v-target).max()),relative_norm=float(np.linalg.norm(v-target)/np.linalg.norm(target-baseline))))
   return
  for h in sorted(set(p[len(prefix)] for p in patterns)):
   walk(layer(a,len(prefix),h,kind),prefix+[h],[p for p in patterns if p[len(prefix)]==h],kind)
 for kind in ('nearest_even','ties_away'):walk(x,[],patterns,kind)
 return sorted(out,key=lambda t:t['relative_norm'])
def validate(pair):
 best=rows(M/'rounding_calibration.csv')[0]
 return next(t for t in simulate(pair,[[int(v) for v in best['mask']]]) if t['rounding']==best['rounding'])
if __name__=='__main__':
 patterns=list(itertools.product([0,7],[0,1,6,7],[0,1,6,7],[0,1,6,7],[0,1,6,7]))
 a=simulate(('C4',0),patterns);write(M/'rounding_calibration.csv',a);print(a[:2])
 with mp.get_context('fork').Pool(5) as pool:write(M/'rounding_validation.csv',pool.map(validate,[('C5',0),('S6',1),('S6',2),('C6',2),('P50',0),('S7-SG',0),('C7-SG',0)]))
