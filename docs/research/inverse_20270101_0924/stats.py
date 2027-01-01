from base import *
from collections import defaultdict
from importlib import import_module
values=defaultdict(dict);metrics=[];effects=[];sums=[];checks=[]
def draws(ids):
 return np.vstack([np.ones(len(ids))/len(ids),weights(ids)])
def stats(x):
 assert np.isfinite(x[0])
 z=x[1:];q=z[np.isfinite(z)]
 assert len(q)>9500
 lo,hi=ci(q)
 return dict(value=x[0],lo=lo,hi=hi,valid=len(q))
def add(m,i,c,k,x):
 assert (m,i,c) not in values[k]
 values[k][m,i,c]=x
def ratio(a,b):return np.divide(a,b,out=np.full_like(a,np.nan),where=b>1e-10)
def groups(data,keys):
 g=defaultdict(list)
 for r in data:g[tuple(r[k] for k in keys.split())].append(r)
 return g
def bank02():
 for (m,i,c),rs in groups(rows(I/'response_by_start.csv'),'model seed color').items():
  assert len(rs)==15 and len(set(t['episode'] for t in rs))==15
  w=draws([int(t['episode']) for t in rs])
  loss,en,pow0=(w@np.array([[float(t[k]) for k in ('loss','signal','predicted')] for t in rs])*15).T
  sums.append(dict(model=m,seed=i,color=c,starts=15,candidates=480,loss=loss[0],signal=en[0],predicted=pow0[0],NSE=loss[0]/en[0]))
  for name,x in [('response_NSE',loss/en),('response_signal',en),('response_loss',loss)]:
   if c in ['Default','Red']:add(m,i,c,name,x)
   else:
    v=values[name].setdefault((m,i,'Panel16'),np.zeros(10001));v+=x/16
 for (m,i),rs in groups(sums,'model seed').items():
  assert len(rs) in (2,18) and len(set(t['color'] for t in rs))==len(rs)
 write(I/'response.csv',sums)
 for (m,i,c),rs in groups(rows(I/'tasks.csv'),'model seed color').items():
  assert len(rs)==50 and [int(t['episode']) for t in rs]==list(ev.episodes)
  add(m,i,c,'success_pp',100*draws(ev.episodes)@np.array([float(t['success']) for t in rs]))
def probes02():
 summary=[];episodes=[];sources=[];historical=rows(F/'h3_color_probes.csv')
 for m,i in cases0:
  f=store/f'probes_{m}_{i}.csv'
  if not f.exists():continue
  for c in ['train',*p.colors]:
   meta=read(store/f'{m}_{i}_{c}.json');dev=meta.pop('deviation')
   sources.append(dict(model=m,seed=i,color=c,**meta,max_error=max(dev.values(),default=''),details=json.dumps(dev)))
  rr=rows(f);summary+=rr
  per=rows(store/f'episodes_{m}_{i}.csv');episodes+=per
  keys='color readout target source subset'
  gr=groups(per,keys);agent={}
  ids=sorted({int(t['episode']) for t in per})
  assert len(ids)==15 and set(ids)==set(int(t['episode']) for t in rows(I/'starts.csv'))
  w=draws(ids)
  for r in rr:
   c,method,t,s,h=a=tuple(r[k] for k in keys.split())
   tab={int(u['episode']):u for u in gr[a]}
   dim=int(next(iter(tab.values()))['dim']);d=len(json.loads(next(iter(tab.values()))['sy']))
   def item(e):
    if e not in tab:return [0.]*(5+d)
    v=tab[e];return [float(v[k]) for k in ['n','sse','sae','sy2','correct']]+json.loads(v['sy'])
   totals=w@np.array([item(e) for e in ids]);n,se,ae,yy,ok=totals.T[:5]
   sst=yy-ratio(sq(totals[:,5:]),n)
   prefix='_'.join([t,method,s,h])
   out={'RMSE':np.sqrt(ratio(se,n*dim)),'MAE':ratio(ae,n*dim)}
   if r['R2']!='':out['R2']=1-ratio(se,sst)
   if method=='agent':agent[c,t,h]=se
   if r.get('incremental_R2'):out['incremental_R2']=1-ratio(se,agent[c,t,h])
   if t=='contact':out.update(accuracy=ratio(ok,n),brier=ratio(se,n))
   for k,x in out.items():
    np.testing.assert_allclose(x[0],float(r[k]),atol=1e-9)
    add(m,str(i),c,prefix+'_'+k,x)
   if (i,s,method,t,h)==(0,'observed','delta','actions','all') and m[0] in 'CD':
    old=next(q for q in historical if q['model']==m and q['color']==('redBlock' if c=='Red' else 'default') and q['target']=='actions' and q['stratum']=='all')
    val=float(r['R2']);ref=float(old['R2']);assert abs(val-ref)<1e-10
    if c=='Red' and m[0]=='C':assert abs(val-[.452,.597,.726,.762][int(m[1])-4])<.0005
    checks.append(dict(model=m,color=c,historical=ref,current=val,difference=val-ref))
 write(I/'features.csv',sources);write(I/'probes.csv',summary);write(I/'discovery.csv',checks)
 write(store/'episode_totals.csv',episodes)
 import gzip
 with (I/'episode_totals.csv.gz').open('wb') as g:g.write(gzip.compress((store/'episode_totals.csv').read_bytes(),mtime=0))
def contrasts():
 for k,v in values.items():
  for g in 'CSD':
   for i in ['0','1','2','rep']:
    diffs={}
    for c in ['Default','Red','Panel16']:
     z={}
     for n in '4567':
      m=g+n
      if i=='rep' and all((m,j,c) in v for j in ('1','2')):v[m,i,c]=(v[m,'1',c]+v[m,'2',c])/2
      if (m,i,c) in v:
       z[n]=v[m,i,c];metrics.append(dict(model=m,seed=i,color=c,metric=k,**stats(z[n])))
     if '4' in z and '6' in z:diffs[c,'delta0']=z['6']-z['4']
     if '5' in z and '7' in z:diffs[c,'delta1']=z['7']-z['5']
     if len(z)==4:diffs[c,'J']=diffs[c,'delta1']-diffs[c,'delta0']
    for a in ('delta0','delta1','J'):
     if ('Default',a) in diffs and ('Red',a) in diffs:diffs['Red-Default',a]=diffs['Red',a]-diffs['Default',a]
    for (c,a),x in diffs.items():
     effects.append(dict(regime=g,seed=i,color=c,contrast=a,metric=k,**stats(x)))
     if (k,g,i,c)==('success_pp','C','0','Red'):assert np.isclose(x[0],dict(delta0=-4,delta1=26,J=30)[a])
 tab={(r['regime'],r['seed'],r['color'],r['contrast'],r['metric']):r['value'] for r in effects}
 for r in effects:
  if r['seed']=='rep':
   a,b=[tab[r['regime'],i,r['color'],r['contrast'],r['metric']] for i in ('1','2')]
   assert np.isclose(r['value'],(a+b)/2)
   r.update(seed1=a,seed2=b,direction_agreement='positive' if min(a,b)>1e-10 else 'negative' if max(a,b)<-1e-10 else 'mixed_or_zero')
 write(I/'metrics.csv',metrics);write(I/'contrasts.csv',effects)
 write(I/'headline.csv',[r for r in effects if r['metric'] in ['actions_delta_observed_all_R2','displacement_delta_predicted_contact_RMSE','response_NSE','success_pp','actions_nested_observed_all_incremental_R2']])
if __name__=='__main__':
 bank02();probes02();contrasts()
