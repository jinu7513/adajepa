from analysis36 import *
from run36 import record
def build(outdir):
 r=frozen();ad=read(home/'admission.json');q=read(queue)
 assert len(set(j['id'] for j in q))==len(q)
 assert ad['ids']==[j['id'] for j in q][:len(ad['ids'])]
 assert sha(O/'four36_queue_before.json')==ad['before'] and sha(O/'four36_queue_after.json')==ad['after']
 assert read(O/'four36_queue_before.json')==q[:ad['original']]
 assert {int(x['id']):x['hex'] for x in rows(X/'colors.csv') if x['preselect']=='1'}==palette
 assert len(set(x['checkpoint'] for x in r['matrix']))==9
 assert len(set(x['key'] for x in r['matrix']))==36
 tasks=[];status=[];gpu=O/'four36_red_gpu.json';diff=O/'four36_trace_difference.json'
 for a,x in zip(matrix,r['matrix'],strict=True):
  m,i,k=a;d=root(*a);id0=name(*a);reason=''
  matches=[j for j in q if j['id']==id0]
  state='reserved' if matches else 'missing'
  try:
   assert x['id']==id0 and x['config']==cfg(*a) and x['command']==cmd(*a)
   if matches:
    item,=matches
    assert (item['model'],item['seed'],item['kind'])==(m,i,id0.split('_')[-1])
    assert item['argv'][1:]==([str(pilots[hue(k)]/'run.py'),m,str(k)] if x['priority']==0 else [str(home/'run36.py'),m,str(i),str(k)])
   if (d/'done.json').exists():
    assert not (d/'failed.json').exists()
    if x['priority']:assert read(gpu)['matrix']==r['matrix_hash'] and read(d/'job.json')==x
    u=record(a,d);v=read(d/'verified.json')
    assert v['hash']==sha(d/'tasks.csv') and v['count']==sum(t['success'] for t in u)
    for t,z in zip(u,rows(d/'tasks.csv'),strict=True):
     assert all(str(t.get(key,t['seed'] if key=='training_seed' else None))==value for key,value in z.items())
    state='completed';tasks+=u
   elif x['priority'] and diff.exists():state='blocked';reason='Red GPU trace under review'
   elif (d/'failed.json').exists():state='invalid';reason='inspect '+str(d/'failed.json')
   elif (d/'active.json').exists():
    state='running' if Path('/proc',str(read(d/'active.json')['pid'])).exists() else 'blocked'
   elif (d/'started').exists():state='blocked';reason='incomplete attempt'
  except Exception as e:state='invalid';reason=type(e).__name__+' '+str(e)[:180]
  status.append(dict(id=id0,model=m,seed=i,color=k,hex=palette[k],priority=x['priority'],key=x['key'],position=ad['ids'].index(id0)+1,status=state,reason=reason))
 states={k:sum(t['status']==k for t in status) for k in ['completed','running','reserved','missing','invalid','blocked']}
 n=states['completed'];assert len(tasks)==n*50==len({(t['task_key'],t['source']) for t in tasks})
 data=rows(home/'references.csv')+tasks;y={}
 for a in itertools.product(models,range(3),labels):
  sub=[v for v in data if (v['model'],int(v['seed']),str(v['color']))==a]
  if not sub:continue
  assert len(sub)==50 and all(t['task_key']==ident([phys,z]) and t['checkpoint']==refs[a[0],a[1],'redBlock']['checkpoint'] for t,z in zip(sub,ev.tasks))
  y[a]=np.array([int(t['success']) for t in sub])
 assert len(y)==n+18
 cells,summary,contrasts,paired=stats(y)
 write(outdir/'reconciliation.csv',status)
 if tasks:write(outdir/'outcomes.csv',tasks)
 else:put(outdir/'outcomes.csv',(home/'references.csv').read_text().splitlines()[0]+'\n')
 for f,t in zip(['cells','summary','contrasts','discordance'],[cells,summary,contrasts,paired]):write(outdir/(f+'.csv'),t)
 for g in groups:write(outdir/(g+'.csv'),[v for v in summary+contrasts if v['group']==g])
 offline=rows(home/'h1.csv')
 for v in offline:
  a=v['model'],int(v['seed']),v['color']
  v['success_pct']=100*y[a].mean() if a in y else None
  v['source']='reference' if a[2] in labels[:2] else 'deployment' if a in y else 'pending'
 write(outdir/'offline_join.csv',offline)
 gate='passed' if gpu.exists() else 'review' if diff.exists() else 'pending'
 if gpu.exists() or diff.exists():save(outdir/'gpu_check.json',read(gpu if gpu.exists() else diff))
 save(outdir/'validation.json',dict(**states,production=len(tasks),required=1800,complete=n==36,checkpoints=9,unique_keys=36,physical=phys,task_list=ident(ev.tasks),references=900,source_episodes=48,red_gpu=gate,pilot_check='passed' if all(t['status']=='completed' for t in status[:8]) else 'pending'))
 put(outdir/'STATUS.md','# PushT 36\n\n'+f'검증 완료 {n}/36 · 신규 결과 {len(tasks)}/1800 · 확장 GPU Red 검사 {gate}\n\n'+' · '.join(f'{k} {v}' for k,v in states.items())+'\n\n[분석표](TABLE.md) · [전체 목록](reconciliation.csv) · [검증 기록](validation.json)\n\n|순번|평가|상태|비고|\n|---:|---|---|---|\n'+''.join(f"|{s['position']}|{s['id']}|{s['status']}|{s['reason']}|\n" for s in status))
 return y,summary,contrasts,offline
if __name__=='__main__':
 from plots import publish
 publish(*build(home))
