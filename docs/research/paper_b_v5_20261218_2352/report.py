from decision import *
import datetime as dt
def trajectories():
 out=[];audit={};effects=[]
 for m in ['S6','C6','S7','C7','S7-SG','C7-SG','P50','P25','P75','P23','Cycle']:
  for t in [0,100,300,1000,3000,*[61929*i for i in range(1,6)]]:
   src='historical';p=K/f'curve_{m}_{t}.json'
   if not p.exists():p=H/p.name;src='recovered'
   if not p.exists():
    p=K/'observations'/(m if '-' in m else m+'-ref')/f'{t}.json';src='native SG' if '-' in m else 'matched ON'
   if not t and not p.exists() and m not in ('C7','S7'):p=K/'curve_shared_0.json';src='shared initialization'
   key=dict(model=m,step=t)
   if not p.exists():
    out.append(dict(**key,reason='no matching saved probe yet'));continue
   a=read(p)
   if 'probe' in a:assert a['probe']==read(U/'manifest.json')['palette']
   assert a['step']==t and np.isclose(a['app']+a['state'],a['total'])
   out.append(dict(**key,source=src,digest=sha(p),**{k:a[k] for k in ['app','state','total','F','transition','action']}))
 for m in ['S7','C7']:
  for t in (0,1,10,11,25,50,100,300):
   files=[K/'observations'/f'{m}-{s}'/f'{t}.json' for s in ['SG','ref']]
   if all(p.exists() for p in files):
    a,b=map(read,files)
    audit[m+str(t)]={k:a[k]==b[k] for k in ['history','target','rng','gpu_rng','action_hash','proprio_hash','probe','weights']}
 for t in sorted(set(r['step'] for r in out)):
  d={r['model']:r['F'] for r in out if r['step']==t and 'F' in r}
  dc=d['C7-SG']-d['C7'] if {'C7-SG','C7'}<=d.keys() else None
  ds=d['S7-SG']-d['S7'] if {'S7-SG','S7'}<=d.keys() else None
  ok=None not in (dc,ds)
  effects.append(dict(step=t,D_C=dc,D_S=ds,D_pair=dc-ds if ok else None,opposite=dc>0 and ds<0 if ok else None,bound=dc+d['S7']-1 if dc!=None and 'S7' in d else None))
 write(X/'sg_curves.csv',out);write(X/'sg_interaction.csv',effects)
 save(X/'match_audit.json',dict(matches=audit,limits='Masks and sample RNG unavailable on historical ON. Weights expected to differ after update 0.',deployment=read(D/'validation.json'),queue=read(E/'queue.json')['state']))
 end=[]
 for a in refrows():
  m=a['model'];seed=int(a['seed'])
  p=Y/f'endpoint_{m}.csv' if '-' in m else (Y/'repeat6.csv' if m=='D6' and seed==1 else N/'mechanism.csv')
  b=next(r for r in rows(p) if r['model']==m and r['seed']==str(seed) and r['mode']=='joint' and r['bank']=='temporal')
  f=next((r['F'] for r in out if r['model']==m and r['step']==309645 and 'F' in r and seed==0),None)
  end.append(dict(model=m,seed=seed,F=f,F_low=f<=.000305 if f!=None else None,A_low=float(a['A'])<=.0465,action_ratio=float(a['Renergy'])/float(a['Denergy']),**{k:a[k] for k in 'radius2 actual error A E NSE Denergy Renergy Dloss Rloss DNSE RNSE'.split()},**{k:b[k] for k in 'DQ RQ Dtransition Rtransition Dprediction Rprediction'.split()}))
 write(X/'sg_endpoint.csv',end)
def deployment():
 tasks=rows(D/'tasks.csv');write(X/'deployment_tasks.csv',tasks)
 e=weights([int(r['episode']) for r in rows(X/'cohort.csv')]);w=np.vstack([np.ones(50)/50,e])
 def vector(a):
  assert len(a)==50
  for j,t in enumerate(rows(X/'cohort.csv')):assert all(a[j][k]==v for k,v in t.items())
  return np.array([float(r['success']) for r in a])
 def point(y):
  lo,hi=ci(y[1:]);return dict(value=y[0],lo=lo,hi=hi)
 def data(records):
  z={}
  for r in records:
   if r['color'] in ['default','redBlock']:z.setdefault((r['model'],r['color']),[]).append(r)
  return {k:vector(v) for k,v in z.items()}
 d=data(tasks);result=[];effects={}
 for (m,c),v in d.items():
  result.append(dict(model=m,metric=c,count=v.sum(),**point(100*(w@v))))
  if '-' in m:
   x=v-d[m[:2],c];effects[m[:2],c]=x
   result.append(dict(model=m,metric=c+'_SG-ON',gain=(x>0).sum(),loss=(x<0).sum(),**point(100*(w@x))))
 for m in ['S7','C7']:
  if (m,'redBlock') in effects and (m,'default') in effects:
   effects[m,'specificity']=effects[m,'redBlock']-effects[m,'default']
   result.append(dict(model=m,metric='Red-Default SG effect',**point(100*(w@effects[m,'specificity']))))
 for c in ['redBlock','default','specificity']:
  if all((m,c) in effects for m in ['C7','S7']):result.append(dict(model='Cross-Same',metric=c,**point(100*(w@(effects['C7',c]-effects['S7',c])))))
 write(X/'deployment_contrasts.csv',result)
 outcomes=rows(N/'outcomes.csv');reps=[];pool={}
 for i in '012':
  r=data([t for t in outcomes if t['seed']==i])
  for label,models0 in [('S7-S6',['S7','S6']),('C7-C6',['C7','C6']),('CS',['C7','C6','S7','S6']),('CD',['C7','C0','D7','D0'])]:
   for unit in ['pp','half-logit']:
    contrasts={}
    for c in ['default','redBlock']:
     if not all((m,c) in r for m in models0):
      reps.append(dict(seed=i,contrast=label,color=c,unit=unit,reason='incomplete cells'));continue
     def evaluate(m):
      v=w@r[m,c]
      return 100*v if unit=='pp' else np.log((50*v+.5)/(50*(1-v)+.5))
     contrasts[c]=sum((-1)**(k%2)*evaluate(m) for k,m in enumerate(models0)) if len(models0)==2 else evaluate(models0[0])-evaluate(models0[1])-evaluate(models0[2])+evaluate(models0[3])
    if len(contrasts)==2:contrasts['specificity']=contrasts['redBlock']-contrasts['default']
    for c,y in contrasts.items():
     reps.append(dict(seed=i,contrast=label,color=c,unit=unit,**point(y)))
     if i!='0':pool.setdefault((label,c,unit),[]).append(y)
 for (label,c,unit),v in pool.items():
  if len(v)==2:
   a=point(np.mean(v,0));reps.append(dict(seed='1+2',contrast=label,color=c,unit=unit,**a,passed=a['value']>=20 and round(a['lo'],10)>0 if (label,c,unit)==('CD','redBlock','pp') else None))
 cl=rows(N/'clusters.csv')
 if not any(r['model']=='D6' and r['seed']=='1' for r in cl):cl.extend(r for r in rows(Y/'repeat6_starts.csv') if r['model']=='D6')
 for i in '012':
  for bank0 in ['temporal','H1']:
   q={}
   for m in ['C6','D6','C7','D7','S6','S7']:
    g=sorted([r for r in cl if (r['model'],r['seed'],r['mode'],r['bank'])==(m,i,'joint',bank0)],key=lambda a:int(a['episode']))
    if not g:continue
    assert len(g)==15
    v=lambda k:W5[:10001]@np.array([float(r[k]) for r in g])
    q[m]=[v('Rprediction')/v('Rtransition'),v('error')/v('actual'),v('actual')/v('Denergy')]
   for b,a in [('C6','D6'),('S7','S6'),('C7','C6'),('D7','D6')]:
    if a not in q or b not in q:continue
    for k,name in enumerate(['Q','tracking','relative']):
     if k==0 and bank0=='H1':continue
     reps.append(dict(seed=i,contrast=b+'-'+a,color=bank0,unit=name,**point(q[b][k]-q[a][k])))
     if k==0:reps.append(dict(seed=i,contrast=b+'-'+a,color=bank0,unit='log Q post hoc',**point(np.log(q[b][k]/q[a][k]))))
 write(X/'replication.csv',reps);write(X/'gates.csv',rows(U/'gates.csv'))
def gradients():
 res=[];adam=[]
 for p in list(Path.home().glob('path_*.json'))+list(H.glob('path_*.json')):
  if not p.name.startswith(('path_source_','path_C7','path_S7')):continue
  q=read(p)
  if 'separate' not in q:continue
  if p.parent!=H:
   if not (H/p.name).exists():save(H/p.name,q)
   continue
  for r in q['separate']:
   key=dict(model=q['model'],step=q['step'],regime=r['regime'])
   res.append(dict(**key,**{k:v for k,v in r.items() if k!='regime'},identity=q['identity_rel'],passed=q['check'],window=q['window']))
   if q['branches']:
    a,b=[next(t for t in q['branches'] if t['branch']==r['regime']+s) for s in ['ON','SG']]
    adam.append(dict(**key,scope='encoder-only replay, not full optimizer',**{k:a[k]-b[k] for k in ['app_dot','state_dot','app_delta','state_delta']},app_pre=a['app_pre'],state_pre=a['state_pre']))
 full=[]
 for p in H.glob('full_*.json'):
  q=read(p)
  if q.get('results'):full.extend(dict(**r,snapshot_complete=q.get('complete')) for r in q['results'])
 if full:write(X/'adam_full.csv',full)
 if res:write(X/'gradient_paths.csv',res)
 if adam:write(X/'adam_virtual.csv',adam)
if __name__=='__main__':trajectories();deployment();gradients()
