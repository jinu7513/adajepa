"""Exploratory only. Compare numerical shifts on all 16 colors without pooling invalid runs."""
from gate27 import *
pairs=[('C4',0),('C5',0),('S6',1),('S6',2),('C6',2),('S7-SG',0),('C7-SG',0),('P50',0)]
out=[]
for m,i in pairs:
 radius=float(next(v['radius2'] for v in d.refrows()+rows(N/'mechanism.csv') if (v['model'],v['seed'],v['bank'],v['mode'])==(m,str(i),'H1','joint')))
 def stats(base):
  en=[]
  for j in range(15):
   p=base/f'panel_{m}_{i}_{j}.npz';a=read(p.with_suffix('.json'));assert sha(p)==a['hash'] and a['scene']==read(H/f'scene{j}.json')['hash']
   y=ctr(np.load(p)['y'].astype(float)[...,:384])
   delta=y[5:,0]-y[0,0];error=y[5:,1]-y[0,1]-delta
   en.append(np.stack([sq(delta).mean(-1)/radius,sq(error).mean(-1)/radius]))
  return np.mean(en,axis=0)
 cpu=stats(O/'ref28' if m in ['C4','C5'] else H);gpu=stats(O)
 out.append(dict(model=m,seed=i,panel='exploratory only',mean_A_CPU=cpu[0].mean(),mean_A_GPU=gpu[0].mean(),mean_E_CPU=cpu[1].mean(),mean_E_GPU=gpu[1].mean(),max_color_change_A=max(abs(cpu[0]-gpu[0])),max_color_change_E=max(abs(cpu[1]-gpu[1]))))
write(M/'numerical_sensitivity.csv',out)
