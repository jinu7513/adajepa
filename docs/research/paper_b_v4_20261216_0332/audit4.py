from cache4 import *
import torch,gate
from types import SimpleNamespace
from datasets.pusht_dset import ColorPairPushTDataset as DS
from scipy.optimize import minimize
import yaml
colors=read('color_controls.json')['paints']
assert list(gate.colors.values())[:3]==['#778899','#003D99','#006B3C']
palette=np.array([colors[c]['rgb'] for c in ['default','blue','green']])
hull={}
for k,r in colors.items():
 q=minimize(lambda x:float(sq((x@palette-r['rgb'])/255)),np.ones(3)/3,method='SLSQP',bounds=[(0,1)]*3,constraints={'type':'eq','fun':lambda w:w.sum()-1},options={'ftol':1e-14})
 assert q.success
 hull[k]=255*np.sqrt(q.fun)
d=np.load(K/'scenes0.npz');pix=[]
for c,x in enumerate(d['h'][0]):
 v,n=np.unique(x.reshape(-1,3),axis=0,return_counts=True)
 pix.append(dict(condition=c,unique=len(n),common=[(v[i].tolist(),int(n[i])) for i in n.argsort()[::-1][:6]]))
save('render_audit.json',dict(claim='H4/B2',size=list(d['h'].shape),hull_refined=hull,pixels=pix,starts=[dict(start=j,episode=original(j)[1]['episode'],**read(K/f'scenes{j}.json')) for j in range(15)]))
def pairs(mode,ep,t):
 d=SimpleNamespace(color_domains=['default','blue','green'],color_seed=0,epoch_shared=SimpleNamespace(value=1),color_pair_mode=mode)
 return np.array([DS.pair_for(d,a,b) for a,b in zip(ep,t)])
out=[]
for step in range(11):
 x,h,u,s,ep,t=torch.load(V/f'batch{step}.pt',weights_only=True)
 z={}
 for m in ['S7-ref','S7-SG','C7-ref','C7-SG']:
  cfg=yaml.safe_load((Y/'configs'/f'{m}.yaml').read_text())
  assert cfg['frameskip']==5 and cfg['training']['mixed_precision']=='bf16' and cfg['training']['seed']==cfg['env']['dataset']['color_seed']==0
  z[m]=pairs(cfg['training']['color_pair_mode'],ep,t)
 for a,b in [('C7-ref','C7-SG'),('S7-ref','S7-SG'),('C7-ref','S7-ref')]:
  match=z[a]==z[b]
  if a[0]==b[0]:assert match.all()
  out.append(dict(step=step,first=a,second=b,windows=len(t),hash=sha(V/f'batch{step}.pt'),history=match[:,0].mean(),target=match[:,1].mean(),both=match.all(1).mean(),pairs=ident(z[a].tolist()),other=ident(z[b].tolist())))
tab('pair_audit.csv',out,'H6','retrospective')
print(pix[0],np.mean([r['history'] for r in out[2::3]]))
