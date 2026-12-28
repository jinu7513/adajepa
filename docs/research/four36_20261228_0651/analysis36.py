from study import *
labels=['Default','Red','0','4','8','12']
groups={'pilot':[0],'replication':[1,2],'pooled':[0,1,2]}
def stats(y):
 w=weights(ev.episodes);out=[];paired=[];summary=[];cells=[]
 def add(g,m,t,vals,unit='pp'):
  x=np.mean(vals,0);lo,hi=ci(100*(w@x))
  r=dict(group=g,model=m,term=t,unit=unit,estimate=100*x.mean(),lo=lo,hi=hi,seed_sd=np.std(np.mean(vals,1)*100,ddof=1) if len(vals)>1 else None)
  (summary if unit=='%' else out).append(r)
  return r
 def pair(m,i,t,b,a):
  both=int((a*b).sum());gain=int(a.sum())-both;loss=int(b.sum())-both
  assert np.isclose(100*(a-b).mean(),2*(gain-loss))
  paired.append(dict(model=m,seed=i,term=t,both_success=both,both_fail=50-both-loss-gain,first_only=loss,second_only=gain,change=2*(gain-loss)))
 z={}
 for m in models:
  for i in range(3):
   v=z[m,i]={k:y[m,i,k] for k in labels if (m,i,k) in y}
   for k,x in list(v.items()):
    r=add(str(i),m,k,[x],'%')
    cells.append(dict(model=m,seed=i,color=k,count=int(x.sum()),n=50,percent=2*int(x.sum()),lo=r['lo'],hi=r['hi'],source='reference' if k in labels[:2] else 'deployment',checkpoint=refs[m,i,'redBlock']['checkpoint']))
    if k!='Default' and 'Default' in v:
     pair(m,i,k+'-Default',v['Default'],x);v[k+'-Default']=x-v['Default']
   for t,a,b in [('O','8','0'),('C','12','4'),('12-8','12','8')]:
    if a in v and b in v:
     v[t]=v[a]-v[b];pair(m,i,t,v[b],v[a])
   if 'C' in v and 'O' in v:
    v['I']=v['C']-v['O'];v['V']=(v['C']+v['O'])/2
    v['four']=np.mean([v[k] for k in labels[2:]],0)
    if 'Default' in v:v['four-Default']=v['four']-v['Default']
 for a,b in [('S7','D7'),('C7','D7'),('S7','C7')]:
  for i in range(3):
   v=z[a+'-'+b,i]={}
   for t in labels+['four','O','C','I','V']:
    if t in z[a,i] and t in z[b,i]:
     v[t]=z[a,i][t]-z[b,i][t]
     if t in labels:pair(a+'-'+b,i,t,z[b,i][t],z[a,i][t])
 for g,ii in {**groups,**{str(i):[i] for i in range(3)}}.items():
  for m in sorted(set(a for a,i in z)):
   for t in sorted(set.intersection(*(set(z[m,i]) for i in ii))):
    if g.isdigit() and m in models and t in labels:continue
    add(g,m,t,[z[m,i][t] for i in ii],'%' if m in models and t in labels+['four'] else 'pp')
 pilot={(m,int(k)):v for (m,i,k),v in y.items() if not i and m in models[1:] and k in labels[2:]}
 if len(pilot)==8:
  sys.path.insert(0,str(pilots[15]))
  from combined import summarize
  for r in summarize(pilot,w):
   key=r['comparison'];t={'bright-dark 15':'O','bright-dark 195':'C','bright-dark mean':'V','change 195 minus 15':'I'}.get(key,key.split()[-1])
   s,=[x for x in summary+out if x['group']=='pilot' and x['model']==r['model'] and x['term']==t]
   np.testing.assert_allclose([s[k] for k in ['estimate','lo','hi']],[r[k] for k in ['estimate','lo','hi']],atol=1e-10)
 return cells,summary,out,paired
if __name__=='__main__':
 fake={(m,i,k):np.random.default_rng(100*n).integers(2,size=50) for n,(m,i,k) in enumerate(itertools.product(models,range(3),labels))}
 c,s,o,p0=stats(fake);assert len(c)==54
 print(len(c),len(s),len(o),len(p0))
