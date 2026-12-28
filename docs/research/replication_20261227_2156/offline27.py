from gate27 import *
def offline():
 lockplan();out=[];contr=[];by=defaultdict(list);dec=[]
 for r in rows(X/'decision_candidates.csv'):by[r['model'],int(r['seed']),int(r['start'])].append(r)
 costs={(r['model'],int(r['seed']),int(r['start']),r['source']):r for r in rows(X/'cost_decomposition.csv')}
 for (m,i,j),rr in by.items():
  assert [int(r['candidate']) for r in rr]==list(range(32))
  col=lambda name:np.array([float(r[name]) for r in rr])
  for s in ('obs','pred'):
   x=lambda k:col(s+'_'+k)
   np.testing.assert_allclose(x('RR')-x('DD'),x('response')+x('common')+x('interaction'),atol=1e-9)
   a=d.diff(x('D'),x('R'));v=d.diff(x('DD')/384,x('RR')/384)
   np.testing.assert_allclose(a['num'],sum(float(y) for k,y in costs[m,i,j,s].items() if k.startswith('t') and len(k)==3),atol=1e-8)
   for key in ['D','R','fixed_DD','fixed_RD','fixed_DR','fixed_RR']:
    y=x(key);z=d.best(y);block=col('block')
    dec.append(dict(model=m,seed=i,start=j,source=s,cost=key,**d.rank(x('R'),y),ties=int((d.gap(y)==0).sum()),physical_regret=block[z].mean()-min(block),gap_shift=sq(d.gap(y-x('R'))),native_num=a['num'],native_den=a['den'],visual_num=v['num'],visual_den=v['den']))
 write(M/'decision_audit.csv',dec)
 t=[r for r in dec if (r['model'],r['seed'],r['source'],r['cost'])==('S7',0,'obs','R')]
 assert len(t)==15
 for k,b in [('native',.08022),('visual',.11922)]:assert abs(sum(r[k+'_num'] for r in t)/sum(r[k+'_den'] for r in t)-b)<1e-5
 for m,i in required+extra:
  if not any((a['model'],a['seed'],a['bank'],a['mode'])==(m,str(i),'H1','joint') for a in d.refrows()+rows(N/'mechanism.csv')):continue
  a=next(a for a in d.refrows()+rows(N/'mechanism.csv') if (a['model'],a['seed'],a['bank'],a['mode'])==(m,str(i),'H1','joint'))
  z=np.load(d.cache(m,i));B2=float(a['radius2']);rs=[]
  for j in range(15):
   h=np.stack([z[f'1_{j}_{c}'][1:,:,:384] for c in [0,1]]).astype(float)
   (u,v),(r,p)=ctr(h);da=r-u;de=p-v-da
   val=lambda x:sq(x).sum()
   rs.append(dict(model=m,seed=i,color='Red',start=j,n=32,B=B2,sumA=val(da),sumE=val(de),D=val(u),R=val(r),loss=val(p-r),A=val(da)/32/B2,E=val(de)/32/B2,U_D=val(da)/val(u),tracking=val(de)/val(da),response=val(p-r)/val(r),zero=0,mean_offset=val((h[1,0]-h[0,0]).mean(0))/B2))
  for k in ['A','E']:np.testing.assert_allclose(np.mean([v[k] for v in rs]),float(a[k]),rtol=1e-5)
  write(O/f'red_{m}_{i}.csv',rs)
if __name__=='__main__':offline()
