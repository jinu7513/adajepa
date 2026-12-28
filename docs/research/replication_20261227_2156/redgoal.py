from gate27 import *
lockplan()
rows2=[];est=[]
for m in ('S7','C7','D7'):
 for i in range(3):
  with np.load(d.cache(m,i)) as z:
   for j in range(15):
    b=d.base(j);block,pose=d.physical(b)
    g=z[f'goal{j}_1'][0].astype(float)
    for l,src in [(1,'observed'),(2,'predicted')]:
     h=np.stack([z[f'1_{j}_{c}'][l] for c in [0,1]]).astype(float)
     a=h[:,:,:384];mu=a.mean(1);r=ctr(a);u=mu-g[:384]
     vis,_=d.decomp(a,np.stack([g[:384]]*2));non=sq(h[1,:,384:]-g[384:])/10
     cost={k:vis[k]/384+non for k in ['DD','DR','RD','RR']}
     for k,y in cost.items():
      p,q=map('DR'.index,k)
      np.testing.assert_allclose(d.gap(vis[k]),2*d.gap(r[q]@u[p])+d.gap(sq(r[q])),rtol=1e-8,atol=1e-9)
      ix=d.best(y);base=d.best(cost['RR'])
      rows2.append(dict(model=m,seed=i,start=j,source=src,cell=k,**d.rank(cost['RR'],y),pair_loss=sq(d.gap(y-cost['RR'])),ties=(d.gap(y)==0).sum(),block=block[ix].mean()-min(block),change=block[ix].mean()-block[base].mean(),pose=pose[ix].mean()-min(pose)))
  for k in ['DD','DR','RD','RR']:
   for src in ['observed','predicted']:
    group=[r for r in rows2 if (r['model'],r['seed'],r['cell'],r['source'])==(m,i,k,src)]
    assert len(group)==15
    for name in ['agree','tau','top5','block','change']:
     est.append(dict(model=m,seed=i,cell=k,source=src,metric=name,**d.summary([v[name] for v in group])))
write(M/'fixed_red_goal_starts.csv',rows2);write(M/'fixed_red_goal.csv',est)
