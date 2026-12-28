from common import *
from scipy.linalg import solve
grid=[.001,.01,.1,1.,10.]
def ridge(x,y,groups,angle=False):
 # Fold-specific isotropic scaling, dual ridge with intercept.
 def fit(sel,alpha):
  a=x[sel];b=y[sel];u=a.mean(0);v=b.mean(0);z=a-u
  gram=z@z.T
  coef=z.T@solve(gram+alpha*np.trace(gram)/len(z)*np.eye(len(z)),b-v,assume_a='pos')
  return lambda w:(w-u)@coef+v
 fold=groups%6;score=[]
 for alpha in grid:
  errs=[]
  for g in range(6):
   z=fold==g
   errs.append(sq(fit(~z,alpha)(x[z])-y[z]))
  score.append(np.concatenate(errs).mean())
 a=grid[np.argmin(score)]
 return fit(np.ones(len(x),bool),a),a
def targets(x,y):
 return {'agent_delta':y[...,:2]-x[...,:2],'block_delta':y[...,2:4]-x[...,2:4],'block_xy':y[...,2:4],'angle':np.stack([np.cos(y[...,4]),np.sin(y[...,4])],-1)}
def run(m,i):
 draw=np.ones((1,15))/15
 lock=locked();data=[banks(j) for j in range(15)]
 start,end,hit=[np.stack([b[t] for b in data]) for t in ['start','end','contact']]
 hit=hit.any(-1);test=targets(start.astype(float),end.astype(float));groups=np.repeat(np.arange(48),3)
 states=np.load(cache/'states.npy')[:192].astype(float).reshape(48,4,7)
 flat=lambda z:z.reshape(-1,z.shape[-1])
 truth=targets(flat(states[:,:-1]),flat(states[:,1:]))
 agent,a=ridge(truth['agent_delta'],truth['block_delta'],groups)
 base=agent(test['agent_delta'])
 truth['block_extra']=truth['block_delta']-agent(truth['agent_delta'])
 test['block_extra']=test['block_delta']
 preds=np.stack([loadpanel(m,i,j)[0][...,:384] for j in range(15)])
 masks={'all':np.ones_like(hit),'contact':hit,'free':~hit}
 output=[];energy=[];start_sums=[];settings=[]
 def score(k,mode,src,t,y):
  target=test[t]
  if t=='angle':
   ang=lambda q:np.arctan2(q[...,1],q[...,0])
   d=ang(y)-ang(target);err=np.arctan2(np.sin(d),np.cos(d))[...,None]
  else:err=y-target
  for label,mask in masks.items():
   n=mask.sum(1);w=draw@n
   mse=div(draw@(sq(err)*mask).sum(1),w*err.shape[-1])
   mae=div(draw@(abs(err).mean(-1)*mask).sum(1),w)
   sd=target[mask].var(0).mean()
   rec=dict(**key(m,i,k),mode=mode,source=src,target=t,group=label,n=int(mask.sum()),starts=int((n>0).sum()),mae=mae[0],rmse=np.sqrt(mse[0]),r2=1-mse[0]/sd if t!='angle' and sd>=1 else None,var=sd)
   if t=='block_extra':
    bm=div(draw@(sq(base-target)*mask).sum(1),w*2)
    rec.update(agent_rmse=np.sqrt(bm[0]),extra_mse_gain=bm[0]-mse[0])
   output.append(rec)
   for j in range(15):start_sums.append(dict(**key(m,i,k),mode=mode,source=src,target=t,group=label,start=j,n=int(n[j]),sse=float((sq(err[j])*mask[j]).sum()/err.shape[-1]),sae=float((abs(err[j]).mean(-1)*mask[j]).sum())))
 for k,c in enumerate(C):
  z=np.load(cache/f'{m}_{i}_{k}.npz');assert str(z['checkpoint'])==lock['pins'][str(cp(m,i))] and z['parity']<=.002
  v=z['z'].astype(float);tr=v[:192].reshape(48,4,384);current=v[192:,None,:]
  dx=flat(np.diff(tr,axis=1));xy=flat(tr[:,1:])
  if k==0:default=dx;transfer={}
  alpha=max(0,(dx*default).sum()/sq(default).sum())
  for t,val in truth.items():
   change=t not in ['block_xy','angle'];feat=dx if change else xy
   local,l=ridge(feat,val,groups)
   if k==0:transfer[t]=local
   settings.append(dict(**key(m,i,k),target=t,penalty=l,agent_penalty=a,alpha=alpha,n=144,episodes=48))
   for ix,src in enumerate(['observed','predicted']):
    features=preds[:,k,ix]-(current if change else 0)
    methods={'transfer':transfer[t](features),'within':local(features)}
    if change and alpha>0:methods['scaled']=transfer[t](features/alpha)
    for label,y in methods.items():score(k,label,src,t,y+(base if t=='block_extra' else 0))
  for j in range(15):
   for label,mask in masks.items():
    ix=mask[j];n=int(ix.sum())
    for center in ['all','within']:
     if n<(2 if center=='within' else 1):continue
     def centered(x):return ctr(x[:,ix]) if center=='within' else ctr(x)[:,ix]
     r,p0=centered(preds[j,k]);d0,_=centered(preds[j,0])
     energy.append(dict(**key(m,i,k),start=j,group=label,center=center,n=n,R=sq(r).sum(),P=sq(p0).sum(),L=sq(r-p0).sum(),D=sq(d0).sum()))
 for f,v in [('probe',output),('errors',start_sums),('energy',energy),('settings',settings)]:write(cache/f'{f}_{m}_{i}.csv',v)
 print(m,i)
if __name__=='__main__':run(*fits[int(sys.argv[1])])
