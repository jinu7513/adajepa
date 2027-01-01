from run01 import *
import collections
from functools import lru_cache
out=[];traces=[];raw=[];effects=[];diagnostics=[];status=[];runs={}
w=np.vstack([np.ones(50)/50,weights(ev.episodes)])
assert len(set(ev.episodes))==48 and w.shape==(10001,50)
def info(x):
 lo,hi=ci(x[1:]);return dict(value=x[0],lo=lo,hi=hi)
def emit(k,tab):
 if tab:write(jdir/(k+'.csv'),tab)
def feedback(d):
 v=[[] for t in ev.tasks]
 for x in map(json.loads,(d/'per_iter_logs.json').read_text().splitlines()):
  v[x['sample_idx']].append(x['fresh_feedback_mse_before_update'])
 assert all(len(q) and np.isfinite(q).all() for q in v)
 return v
@lru_cache(None)
def reference(m,i,k):
 d=root(m,i,k);a=record((m,i,k),d)
 return feedback(d),a
def rate(x,n):
 return np.divide(x,n,out=np.full_like(x,np.nan),where=n>0)
def stats(m,i,mode,metric,x):
 y=np.asarray(x);lo,hi=np.nanquantile(y[1:],[.025,.975]) if np.isfinite(y[1:]).any() else ('','')
 effects.append(dict(model=m,seed=i,mode=mode,metric=metric,value=y[0] if np.isfinite(y[0]) else '',lo=lo,hi=hi))
def report():
 reg=read(spec);assert reg['pins']==pin()
 for m,i,s in cells:
  d=folder(m,i,s);key=dict(model=m,seed=i,mode=s)
  state='reserved'
  if (d/'failed.json').exists():state='failed'
  elif (d/'job.json').exists():state='running' if Path('/proc',str(read(d/'job.json')['pid'])).exists() else 'incomplete'
  if (d/'done.json').exists():
   assert read(d/'done.json')['hash']==sha(d/'tasks.csv') and read(d/'job.json')['registration']==sha(spec)
   r=verify(m,i,s);assert len(r)==50
   out.extend(r);state='validated'
   base=np.array([v['baseline'] for v in r]);new=np.array([v['success'] for v in r])
   run=runs[m,i,s]=dict(control=100*w@base,success=100*w@new,delta=100*w@(new-base))
   if s in ('jump','ramp'):
    old,_=reference(m,i,4);v=feedback(d)
    scores=np.array(list(map(max,old)))
    rows0=[]
    for j,t in enumerate(ev.tasks):
     cut=np.quantile(scores[np.array(ev.episodes)!=t['episode']],.95)
     first=next((n+1 for n,x in enumerate(v[j]) if x>cut),0)
     exposed=len(v[j])>=2;assert exposed==(len(old[j])>=2)
     case=dict(**key,task=j,episode=t['episode'],exposed=int(exposed),threshold=cut,static_false=int(scores[j]>cut),pre=int(first==1),eligible=int(exposed and first!=1),first=first or '',hit=int(first>=2),immediate=int(first==2),miss=int(exposed and not first),delay=first-2 if first>=2 else '',success=new[j],baseline=base[j])
     rows0.append(case);diagnostics.append(case)
     for n,x in enumerate(v[j]):
      traces.append(dict(**key,task=j,step=n+1,mse=x,static_mse=old[j][n] if n<len(old[j]) else '',threshold=cut,alarm=int(x>cut)))
    def field(k):return np.array([a[k] or 0 for a in rows0])
    for k in ['static_false','pre']:run[k]=100*w@field(k)
    for k in ['immediate','hit','miss']:run[k]=100*rate(w@field(k),w@field('eligible'))
    run['delay_if_hit']=rate(w@field('delay'),w@field('hit'))
    run['delta_exposed']=100*rate(w@((new-base)*field('exposed')),w@field('exposed'))
  status.append(dict(**key,status=state))
 for m in ['S7','C7']:
  for i in range(3):
   if all((m,i,s) in runs for s in ['rim8','rim12']):
    runs[m,i,'rim12-rim8']=dict(delta=runs[m,i,'rim12']['delta']-runs[m,i,'rim8']['delta'])
  for s in [*modes,'rim12-rim8']:
   for i,ids in [('0',[0]),('1',[1]),('2',[2]),('replication',[1,2])]:
    if all((m,j,s) in runs for j in ids):
     for metric in runs[m,ids[0],s]:
      stats(m,i,s,metric,np.mean([runs[m,j,s][metric] for j in ids],0))
 emit('jobs',status);emit('tasks',out);emit('effects',effects);emit('catch',diagnostics);emit('feedback',traces)
def offline():
 q=np.vstack([np.ones(15)/15,weights(range(15))]);z=[];runs={}
 for f in sorted(temp.glob('h1_*.csv')):
  r=rows(f);assert len(r)==30;raw.extend(r)
  for k in ('12','8'):
   a=[x for x in r if x['color']==k];assert [int(x['start']) for x in a]==list(range(15))
   m,i=a[0]['model'],a[0]['seed']
   def value(b):return q@np.array([float(x[b]) for x in a])
   for name,u,v in [('observed','R','D'),('predicted','P','G'),('response_NSE','L','R')]:
    before=value(u)/value(v);after=value('rim'+u)/value('rim'+v if v=='R' else v)
    runs[m,i,k,name]=before,after
 for (m,i,k,n),pair in list(runs.items()):
  if i=='1' and (m,'2',k,n) in runs:runs[m,'replication',k,n]=np.mean([pair,runs[m,'2',k,n]],0)
 for (m,i,k,n),(a,b) in runs.items():z.append(dict(model=m,seed=i,color=k,metric=n,baseline=a[0],black=b[0],**info(b-a)))
 emit('starts',raw);emit('offline',z)
 return z
if __name__=='__main__':
 report();z=offline()
 lines=['# PushT boundary and drift ledger','',f"Validated {len(out)//50}/24 deployments. Offline coverage {len(raw)//30}/6 checkpoints.",'','[Jobs](jobs.csv) · [Protocol](PLAN.md)','']
 if out:
  lines+=['[Tasks](tasks.csv) · [Contrasts](effects.csv)','','|Model|Seed|Condition|Static %|Intervention %|Change in pp [95% CI]|','|---|---|---|---|---|---|']
  for r in effects:
   if r['metric']!='delta' or r['mode']=='rim12-rim8':continue
   a,b=[next(v['value'] for v in effects if all(v[k]==r[k] for k in ['model','seed','mode']) and v['metric']==metric) for metric in ('control','success')]
   lines.append('|%s|%s|%s|%.0f|%.0f|%+.1f [%.1f, %.1f]|'%(r['model'],r['seed'],r['mode'],a,b,r['value'],r['lo'],r['hi']))
 if diagnostics:lines+=['','[Catch events](catch.csv) · [Feedback scores](feedback.csv)']
 if z:
  lines+=['','[Matched H1](offline.csv) · [Energy sums](starts.csv)','','|Model|Seed|Color|Observed / Default, original → black|Predicted / Default, original → black|Response NSE, original → black|','|---|---|---|---|---|---|']
  for t in range(0,len(z),3):
   a=z[t];lines.append('|'+a['model']+'|'+a['seed']+'|'+a['color']+'|'+'|'.join('%.3f → %.3f'%(v['baseline'],v['black']) for v in z[t:t+3])+'|')
 put(jdir/'STATUS.md','\n'.join(lines)+'\n')
