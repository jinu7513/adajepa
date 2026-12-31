from design import *
import off as legacy
def main():
 groups=collections.defaultdict(list);out=[];tasks=[];w=weights(ev.episodes)
 for r in rows(Y/'off.csv'):
  m,i,c=r['model'],int(r['seed']),r['color'];d=Path(r['path']);on=Path(refs[m,i,c]['source'])
  a=legacy.verify(m,i,c,d);b=ev.verify(m,i,c,on)
  assert (a==np.array(list(map(int,r['off_bits'])))).all() and sum(b)==int(r['on'])
  assert sha(cp(m,i))==r['checkpoint'] and ev.physical[c]==phys
  assert load(on/'.hydra/config.yaml')==cfg(m,i,c)
  def updates(f):
   z=f/'adajepa_losses.csv'
   return len(rows(z)) if z.exists() else 0
  no,yes=updates(d),updates(on);traces=[json.loads(x) for x in (on/'per_iter_logs.json').read_text().splitlines()]
  assert no==0 and yes==len(traces)
  delta=(b-a)*100;lo,hi=ci(w@delta)
  out.append(dict(model=m,seed=i,color=c,checkpoint=r['checkpoint'],eval_seed=100,physical=phys,off_cfg=sha(d/'.hydra/config.yaml'),on_cfg=sha(on/'.hydra/config.yaml'),off_updates=no,on_updates=yes,params='predictor final layer only',n=50,off=int(a.sum()),on=int(b.sum()),on_minus_off=delta.mean(),lo=lo,hi=hi,on_only=int((delta>0).sum()),off_only=int((delta<0).sum()),source=r['check']))
  groups[m,c].append((i,a,b))
  for t,x,y in zip(ev.tasks,a,b):tasks.append(dict(model=m,seed=i,color=c,task=t['task'],episode=t['episode'],off=x,on=y))
 assert len(groups)==6
 summary=[]
 for (m,c),v in groups.items():
  assert sorted(i for i,_,_ in v)==[0,1,2]
  for lab,ids in [('discovery',[0]),('replication',[1,2]),('all',[0,1,2])]:
   a,b=np.array([(x,y) for i,x,y in v if i in ids]).transpose(1,0,2)*100
   for metric,q in [('ON',b),('OFF',a),('ON-OFF',b-a)]:
    lo,hi=ci(w@q.mean(0));summary.append(dict(model=m,color=c,group=lab,metric=metric,value=q.mean(),sd=q.mean(1).std(ddof=1) if len(ids)>1 else None,lo=lo,hi=hi))
 for f,t in [('adaptation',out),('adaptation_tasks',tasks),('adaptation_summary',summary)]:write(here/(f+'.csv'),t)
if __name__=='__main__':main()
