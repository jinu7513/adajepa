from local15 import *
ep=[int(r['episode']) for r in rows('tasks.csv')]
assert len(ep)==50 and len(set(ep))==48
u,ix=np.unique(ep,return_inverse=True)
w=np.random.default_rng(1215).multinomial(len(u),np.ones(len(u))/len(u),10000)[:,ix]
w=np.vstack([np.ones(50),w]);n=w.sum(1)
data={};gates={}
for r in rows('on.csv'):
 m,i,c=r['model'],int(r['seed']),r['color']
 y=np.array(list(map(int,r['outcome_bits'])))
 assert y.sum()==int(r['success'])
 a=w@y
 data[m,i,c]=np.stack([100*a/n,np.log((a+.5)/(n-a+.5))],1)
 gates[m,i]=r['gate']
for m,i in gates:
 data[m,i,'specificity']=data[m,i,'redBlock']-data[m,i,'default']
pairs=['07','45','67','46','57','T']
out=[]
for ab,k,col in itertools.product(['SD','CD','CS'],pairs,['redBlock','default','specificity']):
 vals={};passset=[]
 for i in range(3):
  ids=[x+b for x in ab for b in ('4567' if k=='T' else k)]
  try:z=np.stack([data[m,i,col] for m in ids])
  except KeyError:continue
  if all(gates[m,i]=='pass' for m in ids):passset.append(i)
  if k=='T':z=np.stack([z[j+1]-z[j] for j in [0,2,4,6]])
  vals[i]=z
 for scope,sel in [('seed0',[0]),('seed1',[1]),('seed2',[2]),('replication',[1,2]),('matched',[0,1,2]),('gates_pass',passset)]:
  seeds=sorted(set(sel)&set(vals))
  for j,scale in enumerate(['pp','logit']):
   r=dict(regimes=ab,objective=k,condition=col,scope=scope,seeds=','.join(map(str,seeds)),n=len(seeds),scale=scale,I='NA',sd='NA')
   if seeds:
    v=np.stack([vals[s][:,:,j] for s in seeds]);a,b,c,d=v.mean(0)
    x=b-a;y=d-c;z=x-y
    r.update(Xlo=a[0],Xhi=b[0],Blo=c[0],Bhi=d[0],X=x[0],B=y[0],I=z[0],lo=ci(z[1:])[0],hi=ci(z[1:])[1],sd=np.std(v[:,1,0]-v[:,0,0]-v[:,3,0]+v[:,2,0],ddof=1) if len(seeds)>1 else 'NA')
    for name,val in [('X',x),('B',y)]:r[name+'_lo'],r[name+'_hi']=ci(val[1:])
   out.append(r)
for r in out:
 if r['scope']=='seed0' and r['regimes']=='CD' and r['condition']=='redBlock':
  if r['scale']=='pp' and r['objective'] in ['07','45','67','T']:assert r['I']==dict(zip(['07','45','67','T'],[44,8,54,46]))[r['objective']]
  print(r['objective'],r['scale'],r['I'],r['lo'],r['hi'])
write('interactions.csv',out)
