from common27 import *
def probe():
 cells=rows(M/'probes.csv')
 out=[]
 for m in ['S7','C7']:
  for i in [0,1]:
   for c in ['default','redBlock']:
    for label in ['observed','predicted']:
     def calc(name):
      a=[t for t in cells if (t['model'],t['seed'],t['color'],t['source'])==(name,str(i),c,label)]
      if not a:return None
      ids=[t['episode'] for t in a]
      return ids,np.sqrt(np.vstack([np.ones(15)/15,weights(ids)])@np.array([float(t['sse'])/int(t['n']) for t in a]))
     a,b=calc(m),calc(m+'-SG')
     if a is None or b is None:continue
     assert a[0]==b[0]
     for k,v in [('ratio',b[1]/a[1]),('delta_px',b[1]-a[1])]:
      out.append(dict(model=m,seed=i,color=c,source=label,metric=k,ON=a[1][0],SG=b[1][0],effect=v[0],lo=ci(v[1:])[0],hi=ci(v[1:])[1]))
 write(M/'probe_changes.csv',out)
def deployment():
 a=rows(M/'tasks.csv')
 by={}
 for t in a:
  if t['seed']=='0':by.setdefault((t['model'],t['color']),[]).append(t)
 out=[]
 for m in ['Cycle','P23']:
  for c in ['default','redBlock']:
   if (m,c) not in by:continue
   t=by[m,c];w=np.vstack([np.ones(50)/50,weights([r['episode'] for r in t])])
   def values(x,y):
    assert [[v[k] for k in ['episode','segment_index','offset','rollout_and_planner_seed']] for v in by[x,y]]==[[v[k] for k in ['episode','segment_index','offset','rollout_and_planner_seed']] for v in t]
    return np.array([int(v['success']) for v in by[x,y]])
   a=values(m,c)
   for x,y in [('none',c),('S7',c),('C7',c),*([(m,'default')] if c=='redBlock' else [])]:
    b=values(x,y) if x!='none' else np.zeros(50)
    v=100*w@(a-b)
    out.append(dict(model=m,color=c,comparator=x,condition=y,success=sum(a),other=sum(b),net_pp=v[0],lo=ci(v[1:])[0],hi=ci(v[1:])[1],wins=sum(a>b),losses=sum(a<b)))
 write(M/'deployment.csv',out)
probe();deployment()
