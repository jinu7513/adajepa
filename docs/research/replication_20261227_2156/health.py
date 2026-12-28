from common27 import *
import instrument as io,features as f,torch
from collections import defaultdict
torch.set_grad_enabled(False);torch.set_num_threads(1)
os.chdir(M)
exec('wrap='+(D/'offline.py').read_text().split('wrap=',1)[1].split('def geometry()')[0])
def replay(split):return [dict(np.load(t)) for t in sorted(f.a.REPLAYS.glob(split+'_*.npz'))]
traces=replay('val');contact=np.stack([t['contact'].reshape(-1,5).any(1)[2:20] for t in traces]).flatten()
raw=[np.stack([t['states'][::5,:2] for t in replay(s)]) for s in ['train','val']]
def observe(m,i,epoch):
 d=path(m,i);ck=d/f'checkpoints/model_{epoch}.pth'
 cfg=f.a.OmegaConf.load(d/'hydra.yaml')
 net=f.a.load_model(ck,cfg,int(cfg.num_action_repeat),torch.device('cpu')).eval()
 step=epoch*61929;h=sha(ck)
 with io.safe(net):
  x=io.probe();z=torch.cat([net.encoder(net.encoder_transform(t)).reshape(len(t),384) for t in x.flatten(0,2).split(12)]).reshape(*x.shape[:3],384).double().numpy()
  a=io.measure(net)
 mu=z[:,:3].mean(2);assert np.isclose(a['state'],sq(mu-mu.mean((0,1))).mean())
 pack(O/f'states_{m}_{i}_{step}.npz',mu=mu,episode=te[:8])
 if i==0 and m in ('C7','S7'):
  assert np.isclose(a['F'],read(K/f'curve_{m}_{step}.json')['F'],rtol=1e-5)
 save(O/f'curve_{m}_{i}_{step}.json',dict(model=m,step=step,checkpoint=h,**a))
def health(m,i,z):
 assert np.array_equal(z['ep'],np.repeat(ve,18))
 data=z['tr'].astype(float);assert data.shape==(864,384)
 fit=ridge(data,pose(train[:,2:20].reshape(-1,3)))
 dx=np.diff(data.reshape(48,18,384),axis=1).reshape(-1,384)
 delta=change(train[:,2:20]);agent=np.diff(raw[0][:,2:20],axis=1).reshape(-1,2)
 baseline=ridge(agent,delta);residual=ridge(dx,delta-baseline(agent))
 test=np.diff(raw[1][:,2:21],axis=1).reshape(-1,2)
 dt=change(val[:,2:21]);mag=np.sqrt(sq(dt[:,:2]))
 out=[];probes=[]
 for c in ['default','redBlock']:
  x,y,p=z[c].astype(float);loss=sq(y-p);energy=sq(y-x)
  for label,v in [('observed',y),('predicted',p)]:
   q=fit(v);target=val[:,3:21].reshape(-1,3);a=q[:,:2]-target[:,:2];b=wrap(np.arctan2(q[:,3],q[:,2])-target[:,2])
   err=baseline(test)+residual(v-x)-dt
   for j in range(15):
    inds=slice(j*18,(j+1)*18)
    probes.append(dict(model=m,seed=i,color=c,source=label,episode=int(ve[j]),sse=sq(a[inds]).sum(),angle_sse=sq(b[inds]).sum(),n=18))
   for status in [True,False]:
    for level in [-1,0,1,2]:
     sel=(contact==status)&((np.digitize(mag,[1,10])==level) if level!=-1 else True)
     if not sel.any():continue
     var=sq(ctr(np.vstack([x[sel],y[sel]]))).mean()
     mae=lambda a:np.abs(a[sel,:2]).mean()
     out.append(dict(model=m,seed=i,color=c,source=label,contact=int(status),bin=['lt1','1to10','ge10','all'][level],count=sel.sum(),physical_px=mag[sel].mean(),block_mae=mae(err),agent_only_mae=mae(baseline(test)-dt),transition=energy[sel].mean(),variance=var,transition_ratio=energy[sel].mean()/var,error=loss[sel].mean(),Q=loss[sel].sum()/energy[sel].sum()))
 return out,probes
def main():
 a=[];b=[];geo=[]
 for m,i in [('S7',0),('C7',0),('S7-SG',0),('C7-SG',0),('S7',1),('C7',1),('S7-SG',1),('C7-SG',1),('C7-late',0),('S7-late',0)]:
  ck=path(m,i)/'checkpoints/model_5.pth'
  if not ck.exists():continue
  for e in [5,3,1]:
   t=path(m,i)/f'checkpoints/model_{e}.pth'
   if not t.exists():continue
   g=O/f'curve_{m}_{i}_{61929*e}.json'
   if not g.exists():observe(m,i,e)
   assert read(g)['checkpoint']==sha(t)
   geo.append(dict(seed=i,**read(g)))
  p=(V if '-' in m else E)/f'{m}_0.npz' if i==0 and 'late' not in m else O/f'{m}_{i}.npz'
  if not p.exists():continue
  tag=read(p.with_suffix('.json'));assert tag['checkpoint']==sha(ck) and tag['cache']==sha(p)
  u,v=health(m,i,np.load(p));a+=u;b+=v;print(m,i)
 write(M/'health.csv',a);write(M/'probes.csv',b);write(M/'geometry.csv',geo)
 guard=[]
 for x in 'SC':
  vals=[]
  for m in [x+'7',x+'7-late']:
   r=[t for t in b if t['model']==m and t['seed']==0 and t['color']=='default' and t['source']=='observed']
   t=[y for y in rows(M/'tasks.csv') if y['model']==m and y['seed']=='0' and y['color']=='default']
   if len(r)!=15 or len(t)!=50:break
   def w(ids):return np.vstack([np.ones(len(ids))/len(ids),weights(ids)])
   z=np.load(O/f'states_{m}_0_309645.npz');v=z['mu'];wt=w(z['episode'])
   var=wt@sq(v).mean(1)-sq(wt@v.mean(1));probe=np.sqrt(w(ve)@np.array([y['sse']/18 for y in r]))
   vals.append([100*w([y['episode'] for y in t])@np.array([int(y['success']) for y in t]),var,probe])
  if len(vals)==2:
   for k,(u,v) in enumerate(zip(*vals)):
    if k and min(u)<1e-10:continue
    effect=v/u if k else v-u;lo,hi=np.quantile(effect[1:],[.05,.95])
    guard.append(dict(pair=x,metric=['Default_pp','state_ratio','xy_ratio'][k],ON=u[0],late=v[0],estimate=effect[0],lo05=lo,hi95=hi,passed=[min(lo,effect[0])>=-10,min(lo,effect[0])>=.75 and max(hi,effect[0])<=1.25,max(hi,effect[0])<=1.20][k]))
 if guard:write(M/'guardrails.csv',guard)
if __name__=='__main__':main()
