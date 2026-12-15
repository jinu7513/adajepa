from common15 import *
import gate, offsets as a
from pair15 import levels
W15=weights(range(15));raw=[];stats=[];missing=[]
cohort=B/'transition_geometry_followup/20261201_v2/full_h1/bank'
starts=[read(cohort/f'start_{j:03}.json')['episode'] for j in range(15)]
assert len(set(starts))==15
a.banks()
def val(m,i):
 p=Z/f'{m}_{i}.npz'
 if p.exists():
  q=read(p.with_suffix('.json'));assert q['cache']==sha(p) and q['checkpoint']==sha(cp(m,i))
  with np.load(p) as f:
   if 'tr' in f:return f['ep'],f['tr'],np.array([f[c] for c in ('default','redBlock')],float)
 out=[]
 for c in ['default','redBlock','train']:
  f,k=gate.cache(m,i,c)
  if not f.exists():return None
  with np.load(f) as z:
   x=z[k+'z'].astype(float)
   if c=='train':return ep,x,np.array(out)
   ep=z[k+'episode']
   if c=='default':ref=[z[k+t] for t in ['episode','actions','physical_state']]
   for v,t in zip(ref,['episode','actions','physical_state']):np.testing.assert_array_equal(v,z[k+t])
   out.append([x,z[k+'next_z'],x+z[k+'predicted_delta']])
def candidates(m,i,mode):
 if mode!='joint' or (m in ('D7','S7','C7')):
  arr=[[a.data(m,i,mode,1,j,c)[:4] for j in range(15)] for c in range(2)]
 else:
  f=Z/f'{m}_{i}.npz'
  if not f.exists():return None
  with np.load(f) as z:arr=[[[*z[f'1_{j}_{c}'],z[f'goal{j}_{c}']] for j in range(15)] for c in range(2)]
 return np.array([[v[:3] for v in vs] for vs in arr],float).transpose(0,2,1,3,4),np.array([v[3][0] for v in arr[1]],float)
def measure(ids,t,r2,goal=None):
 h=goal is not None
 x,y,p=t[...,:384].transpose(1,0,2,3,4)
 assert x.shape==(2,15,32 if h else 18,384)
 d=y-x;pred=p-x;err=p-y
 f=ctr if h else lambda x:x
 u,v=f(d[1]-d[0]),f(pred[1]-pred[0])
 np.testing.assert_allclose(v-u,f(err[1]-err[0]),atol=1e-9)
 def energy(x):return sq(x).mean(-1)
 def dot(x,y):return (x*y).sum(-1).mean(-1)
 dct=dict(actual=energy(u),predicted=energy(v),error=energy(v-u),dot=dot(u,v),state_gap=energy(x[1]-x[0]))
 for c,k in enumerate(['D','R']):
  y0=f(d[c]);p0=f(pred[c])
  dct.update({k+s:z for s,z in dict(variance=energy(x[c]-x[c].mean((0,1))),transition=energy(d[c]),prediction=energy(err[c]),energy=energy(y0),power=energy(p0),loss=energy(p0-y0),dot=dot(y0,p0)).items()})
 dct['swap_error']=energy(f(pred[0])-f(d[1]))
 if h:
  dct['common']=sq((err[1]-err[0]).mean(1))
  np.testing.assert_allclose(dct['common']+dct['error'],energy(err[1]-err[0]),atol=1e-8)
  truth=t[1,1];base=t[1,2];swap=base.copy();swap[:,:,:384]=ctr(t[0,2,:,:,:384])+p[1].mean(1,keepdims=True)
  for name,which in [('native',base),('transfer',swap)]:
   dct[name]=np.array([a.rank(a.cost(q,g),a.cost(y,g),{})['regret'] for q,y,g in zip(which,truth,goal)])
  dct['delta_regret']=dct['transfer']-dct['native']
 def metrics(b):
  q=dict(b)
  def ratio(x,y):return x/np.maximum(y,1e-20)
  for k in ['D','R']:
   den=b[k+'energy'];pw=b[k+'power']
   q[k+'Q']=ratio(b[k+'prediction'],b[k+'transition'])
   q[k+'NSE']=ratio(b[k+'loss'],den);q[k+'RMS']=np.sqrt(ratio(pw,den))
   q[k+'cos']=ratio(b[k+'dot'],np.sqrt(pw*den));q[k+'energy_norm']=ratio(den,r2)
  q.update(A=ratio(b['actual'],r2),P=ratio(b['predicted'],r2),E=ratio(b['error'],r2),NSE=ratio(b['error'],b['actual']),cos=ratio(b['dot'],np.sqrt(b['actual']*b['predicted'])),RMS=np.sqrt(ratio(b['predicted'],b['actual'])),swap=ratio(b['swap_error'],b['Renergy']),delta=ratio(b['swap_error']-b['Rloss'],b['Renergy']))
  return q
 key=dict(**ids,bank='H1' if h else 'temporal',radius2=r2,radius=np.sqrt(r2))
 for j in range(15):raw.append(dict(**key,cluster=j,episode=int(starts[j] if h else eps[j]),**{k:v[j] for k,v in dct.items()}))
 point=metrics({k:v.mean() for k,v in dct.items()});boot=metrics({k:W15@v for k,v in dct.items()})
 assert np.isfinite(list(point.values())).all()
 for k,v in boot.items():point[k+'_lo'],point[k+'_hi']=ci(v)
 stats.append(dict(**key,**point,unstable=int(r2<1e-8 or min(point[k] for k in ('Dvariance','Rvariance','Renergy','Denergy','actual'))<1e-3*r2)))
def fresh(m,i,mode):
 import torch
 from scripts import frozen_predictor_study as lib
 from omegaconf import OmegaConf
 root=a.D if m=='D7' else a.F
 d=root/f'fits/{m}_{mode}_seed{i}_n8192'
 ck=d/'predictor_step10000.pt';assert sha(ck)==read(d/'complete.json')['checkpoint_sha256']
 net=lib.fresh(OmegaConf.load(folder(m)/'hydra.yaml'),i,'cpu')
 net.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['predictor']);net.eval()
 global shared
 from scripts.robustness_suite.analyse import REPLAYS,ACTION_MEAN,ACTION_STD,PROPRIO_MEAN,PROPRIO_STD
 path=W/f'similarity_cache_20261214/{m}_0.npz'
 assert sha(path)==read(R/'similarity_audit_2026-12-14/prepared.json')['files'][str(path)]
 out=[]
 with torch.no_grad(),np.load(path) as f:
  if 'shared' not in globals():
   ref=read(a.F/'protocol.json')['reference'];assert sha(ref['path'])==ref['sha256']
   z=torch.load(ref['path'],map_location='cpu',weights_only=False)
   ts=[dict(np.load(k)) for k in sorted(REPLAYS.glob('val_*.npz'))]
   np.testing.assert_array_equal(f['ep'],np.repeat([r['episode'] for r in ts],18))
   act=torch.tensor(np.stack([r['actions'] for r in ts]),dtype=torch.float32)
   state=torch.tensor(np.stack([r['states'][::5,[0,1,5,6]] for r in ts]),dtype=torch.float32)
   h=z['proprio_encoder'].eval()((state[:,:20]-PROPRIO_MEAN)/PROPRIO_STD)
   b=z['action_encoder'].eval()(((act-ACTION_MEAN)/ACTION_STD).reshape(15,20,10))
   ab=torch.cat([h,b],-1);shared=torch.stack([ab[:,j:j+3] for j in range(18)],1).flatten(0,1)
  for c in ['default','redBlock']:
   x=torch.cat([torch.from_numpy(f[c][:,:,:384]),shared],-1)
   p=torch.cat([lib.predictor_output(net,z,mode)[:,-1,:384] for z in x.split(128)])
   out.append([x[:,2,:384].numpy(),f[c+'_y'],p.numpy()])
 return np.array(out,float)
for m,i in gate.models+[('S0',0)]+[(r['model'],int(r['seed'])) for r in rows('cells.csv') if (r['model'],int(r['seed'])) not in gate.models and r['color']=='default' and (r['model'],int(r['seed']))!=('S0',0)]+[(m,0) for m in ['S6','S5','S4','P25','P50','P75'] if (Z/f'{m}_0.npz').exists() and not any(r['model']==m for r in rows('cells.csv'))]:
 z=val(m,i)
 if z is None:missing.append([m,i,'temporal']);continue
 ep,tr,t=z;eps=np.unique(ep);assert np.array_equal(ep,np.repeat(eps,18)) and tr.shape==(864,384)
 r2=sq(ctr(tr.astype(float))).mean()
 for mode,s in [('joint',i)]+(list(itertools.product(['direct','residual'],range(3))) if m in ['D7','S7','C7'] and i==0 else []):
  key=dict(model=m,seed=s,mode=mode)
  u=t if mode=='joint' else fresh(m,s,mode)
  measure(key,u.reshape(2,3,15,18,384),r2)
  b=candidates(m,s,mode)
  if b is not None:measure(key,b[0],r2,b[1])
  else:missing.append([m,s,'H1'])
 print(m,i,flush=True)
write('mechanism.csv',stats);write('clusters.csv',raw);save('missing.json',missing)
