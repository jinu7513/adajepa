from local15 import *
import gate
from collections import defaultdict
raw=[];per=[];boots=defaultdict(list);rng=np.random.default_rng(120615)
wt=weights(range(15))
for m,i in itertools.product(['D7','S7','C7'],range(3)):
 f=W/f'action_offset_cache14/{m}_{i}.npz'
 assert sha(f)==read(f.parent/'files.json')[str(f)]
 t,p=gate.cache(m,i,'train')
 with np.load(t) as z:train=z[p+'z'].astype(float)
 train=ctr(train);v=sq(train).mean()
 _,_,q=np.linalg.svd(train,full_matrices=False)
 rand=np.linalg.qr(np.random.default_rng(15).normal(size=(384,32)))[0]
 with np.load(f) as z:
  for h in (1,3):
   b=np.array([[z[f'{h}_{j}_{c}'] for j in range(15)] for c in (0,1)],float)[:,:,:,int(h==3):,:384]
   y=ctr(b[:,:,1]);pred=ctr(b[:,:,2]);err=pred-y
   assert y.shape==(2,15,32-int(h==3),384)
   for basis,proj in [('full',lambda x:x),('top32',lambda x:x@q[:32].T),('orthogonal',lambda x:x-(x@q[:32].T)@q[:32]),('random32',lambda x:x@rand)]:
    a,r=proj(y);e,d=proj(err);u=r-a;hat=proj(pred[1]-pred[0])
    def en(x):return sq(x).mean(1)
    def dot(x,y):return (x*y).sum(-1).mean(1)
    stats=dict(ER=en(d),ED=en(e),K=dot(e,d),Etrack=en(hat-u),A=en(u),Red_energy=en(r),Default_energy=en(a),P=en(hat),perm_expected=en(hat)+en(u))
    np.testing.assert_allclose(stats['Etrack'],stats['ER']+stats['ED']-2*stats['K'],atol=1e-10)
    order=np.array([rng.permutation(hat.shape[1]) for _ in range(15)])
    stats['permuted']=en(hat[np.arange(15)[:,None],order]-u)
    key=dict(model=m,seed=i,H=h,basis=basis,candidates=hat.shape[1],radius2=v)
    for j in range(15):raw.append(dict(**key,start=j,**{k:x[j] for k,x in stats.items()}))
    values={k:np.r_[x.mean(),wt@x]/v for k,x in stats.items()}
    values.update(NSE=values['Etrack']/values['A'],cos=values['K']/np.sqrt(values['ED']*values['ER']),red_NSE=values['ER']/values['Red_energy'],default_NSE=values['ED']/values['Default_energy'],cancellation=2*values['K']/(values['ER']+values['ED']),zero_NSE=np.ones(10001),shuffle_NSE=values['perm_expected']/values['A'])
    np.testing.assert_allclose(values['Etrack'],values['ER']+values['ED']-2*values['K'],atol=1e-10)
    per.append(dict(**key,**{k:x[0] for k,x in values.items()}))
    for k,x in values.items():boots[m,h,basis,k].append(x)
out=[]
for (m,h,b,k),a in boots.items():
 z=np.mean(a,0);lo,hi=ci(z[1:]);out.append(dict(model=m,H=h,basis=b,metric=k,mean=z[0],sd=np.std(np.array(a)[:,0],ddof=1),lo=lo,hi=hi))
 if b=='full' and k in ('NSE','ER','ED','K','red_NSE','cancellation','cos'):print(m,h,k,round(z[0],5))
 if b=='full' and k=='NSE' and h==1:assert abs(z[0]-dict(D7=1.179,S7=.431,C7=1.248)[m])<.001
contrasts=[]
for (m,h,b,k),v in boots.items():
 for ref in ['D7','S7']:
  if m==ref or m=='D7':continue
  x=np.mean(v,0)-np.mean(boots[ref,h,b,k],0);lo,hi=ci(x[1:])
  contrasts.append(dict(model=m,reference=ref,H=h,basis=b,metric=k,diff=x[0],lo=lo,hi=hi))
write('cross_terms.csv',out);write('cross_seeds.csv',per);write('cross_raw.csv',raw);write('cross_contrasts.csv',contrasts)
