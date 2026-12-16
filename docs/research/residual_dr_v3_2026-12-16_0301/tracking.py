from v3 import *
import offsets as o,gate
o.banks()
rates=[];dec=[];zero=[];raw=[]
w=np.vstack([np.ones(15)/15,weights(range(15)),(1-np.eye(15))/14])
def summarize(r,key):
 for col,den in [('A',None),('E',None),('P',None),('K',None),('ER',None),('ED',None),('E','A'),('ER','red'),('ED','default'),('swap','red'),('one','A'),('both','A')]:
  if col not in r[0]:continue
  x=w@np.array([v[col] for v in r])
  if den:x/=w@np.array([v[den] for v in r])
  rates.append(dict(**key,metric=col+('/'+den if den else ''),value=x[0],lo=ci(x[1:10001])[0],hi=ci(x[1:10001])[1],loo_min=x[-15:].min(),loo_max=x[-15:].max(),without0=x[-15]))
def stat(y,p,r2,j,center=True):
 d,r=y;u,v=p;e=r-d;b=v-u
 energy=lambda x:sq(x).mean()/r2
 s=dict(A=energy(e),E=energy(b-e),P=energy(b),ER=energy(v-r),ED=energy(u-d),K=((v-r)*(u-d)).sum(-1).mean()/r2,red=energy(r),default=energy(d),swap=energy(u-r))
 np.testing.assert_allclose(s['E'],s['ER']+s['ED']-2*s['K'],atol=1e-10)
 if center:
  perm=np.random.default_rng(1216+j).permutation(len(d));s.update(one=energy(v[perm]-u-e),both=energy(b[perm]-e))
 return s
for m,i in itertools.product(['D7','S7','C7'],range(3)):
 radius=float(next(x['radius2'] for x in rows(Y/'cross_seeds.csv') if x['model']==m and x['seed']==str(i)))
 key=dict(model=m,seed=i,bank='temporal',basis='full',k=0)
 q=[]
 for c in ['default','redBlock']:
  f,t=gate.cache(m,i,c)
  with np.load(f) as z:q.append([z[t+'observed_delta'],z[t+'predicted_delta']])
 y,p=np.array(q,float).reshape(2,2,15,18,384).transpose(1,0,2,3,4)
 rs=[stat(y[:,j],p[:,j],radius,j,False) for j in range(15)]
 summarize(rs,key);raw.extend(dict(**key,start=j,**s) for j,s in enumerate(rs))
 for h in [1,3]:
  for mode in ['joint','direct','residual']:
   yy=[];pp=[]
   for j in range(15):
    x,y,p,g,s=map(np.stack,zip(*(o.data(m,i,mode,h,j,c) for c in range(2))))
    cut=int(h==3);y=y[:,cut:];p=p[:,cut:];end=o.ends[h,j][cut:]
    assert np.array_equal(y[0,:,384:],y[1,:,384:])
    yy.append(y[:,:,:384]);pp.append(p[:,:,:384])
    for c in [0,1]:
     goal=g[c,0];phys=o.physical(end,s[c,0]);block=phys['block']
     truth=o.cost(y[c],goal);base=None
     for method in (['native','half','swap','oracle'] if c else ['native']):
      v=p[c].copy()
      if c:
       orig=ctr(v[:,:384])
       v[:,:384]+=ctr(y[c,:,:384])-orig if method=='oracle' else {'native':0,'half':.5,'swap':1}[method]*(ctr(p[0,:,:384])-orig)
       np.testing.assert_allclose(v[:,:384].mean(0),p[c,:,:384].mean(0),atol=1e-9)
      if method=='native':assert np.array_equal(v,p[c])
      costs=o.cost(v,goal);ix=costs==costs.min()
      if base is None:base=ix
      a=dict(model=m,mode=mode,training_seed=i if mode=='joint' else 0,frozen='NA' if mode=='joint' else m+'_0',fresh_seed='NA' if mode=='joint' else i,H=h,start=j,color=['default','redBlock'][c],intervention=method,chosen=' '.join(map(str,np.flatnonzero(ix)+cut)),changed=int(not np.array_equal(ix,base)),margin=np.diff(np.sort(costs)[:2])[0],regret=(truth[ix].mean()-truth.min())/np.ptp(truth),block=block[ix].mean()-block.min(),visual=sq(v[ix,:384]-goal[:384]).mean()/384,proprio=sq(v[ix,384:]-goal[384:]).mean()/10,xy2=400*phys['pos'][ix].mean(),angle2=phys['ang'][ix].mean()*(np.pi/9)**2)
      dec.append(a)
      if j==0:zero.append(dict(**a,cost27=costs[27-cut],rank27=1+int((costs<costs[27-cut]).sum()),block27=block[27-cut]))
   if mode!='joint':continue
   y=ctr(np.array(yy));p=ctr(np.array(pp));groups={}
   for j in range(15):
    X=np.delete(y[:,0],j,0).reshape(-1,384)
    pc=np.linalg.eigh(X.T@X)[1][:,::-1];rnd=np.linalg.qr(np.random.default_rng(1216+j).normal(size=(384,8)))[0]
    for k in [0,1,2,4,8]:
     for name,b in ([('full',pc)] if not k else [('remove_pca',pc),('remove_random',rnd)]):
      project=lambda x:x-(x@b[:,:k])@b[:,:k].T
      groups.setdefault((name,k),[]).append(stat(project(y[j]),project(p[j]),radius,j))
   for (name,k),rs in groups.items():
    key=dict(model=m,seed=i,bank=f'H{h}',basis=name,k=k)
    summarize(rs,key);raw.extend(dict(**key,start=j,**s) for j,s in enumerate(rs))
 print(m,i,flush=True)
 write('tracking.csv',rates);write('tracking_starts.csv',raw);write('start0.csv',zero);write('decisions.csv',dec)
