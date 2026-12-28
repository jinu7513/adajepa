from pilot import *
import fcntl
def check():
 r=read(here/'preflight.json');p.preflight()
 assert r['tasks']==ident(p.ev.tasks) and r['plan']==sha(here/'PLAN.md') and r['script']==sha(here/'pilot.py')
 assert r['commands']==[command(m,k) for m,k in cells]
 for m in ['C7','S7']:assert sha(p.ck(m))==r['checkpoint'][m]
 return r
def validate(m,k):
 d=target(m,k);r=read(here/'preflight.json')
 assert yaml.safe_load((d/'.hydra/config.yaml').read_text())==config(m,k)
 assert p.ev.base.physical_targets(d/'plan_targets.pkl')==p.ev.physical['default']
 assert sha(p.ck(m))==r['checkpoint'][m]
 with open(d/'plan_targets.pkl','rb') as f:t=pickle.load(f)
 counts={}
 for key in ['obs_0','obs_g']:
  x=t[key]['visual'];n=(x==np.array(list(bytes.fromhex(paints[k][1:])))).all(-1).reshape(50,-1).sum(1)
  counts[key]=int(n.min());assert n.min()>0,counts
 y=p.ev.base.terminal_outcomes(d);assert set(y)==set(range(50))
 write(d/'tasks.csv',[dict(**t,model=m,training_seed=0,color=k,success=int(y[j]),checkpoint=r['checkpoint'][m]) for j,t in enumerate(p.ev.tasks)])
 save(d/'verified.json',dict(count=sum(y.values()),time=stamp(),pixels=counts,hash=sha(d/'tasks.csv')))
def analyze():
 os.environ['CUDA_VISIBLE_DEVICES']=''
 w=weights(p.ev.episodes);data=[];summ=[];ys={};offline=rows(M/'runs.csv');table=[]
 for m,k in cells:
  d=target(m,k)
  a={t:float(next(r['value'] for r in offline if (r['model'],r['seed'],r['color'],r['metric'])==(m,'0',str(k),t))) for t in ['A','E','U_D','response','tracking']}
  src=[x for x in rows(O/f'metric_{m}_0.csv') if x['color']==str(k)];assert len(src)==15
  a['color_action_energy']=float(np.mean([float(x['R'])/(32*float(x['B'])) for x in src]))
  table.append(dict(model=m,id=k,hex=paints[k],**a,default_action_energy=a['A']/a['U_D'] if a['U_D'] else None))
  if not (d/'verified.json').exists():continue
  assert read(d/'verified.json')['hash']==sha(d/'tasks.csv')
  q=rows(d/'tasks.csv');assert [int(r['episode']) for r in q]==p.ev.episodes
  data+=q;ys[m,k]=np.array([int(r['success']) for r in q])
 def add(label,y):
  lo,hi=ci(100*(w@y));summ.append(dict(condition=label,n=50,count_or_net=int(y.sum()),percent_or_pp=100*y.mean(),lo=lo,hi=hi,gains=int((y>0).sum()),losses=int((y<0).sum())))
 for key,y in ys.items():add(name(*key),y)
 for m in ['S7','C7']:
  if all((m,k) in ys for k in paints):add(m+' bright minus dark',ys[m,12]-ys[m,4])
 if len(ys)==4:add('S7 minus C7 change',ys['S7',12]-ys['S7',4]-ys['C7',12]+ys['C7',4])
 if data:write(here/'outcomes.csv',data);write(here/'success.csv',summ)
 write(here/'offline.csv',table)
 print('validated',len(ys))
def execute(m,k):
 assert (m,k) in cells
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==p.n.UUID and os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')=='1'
 d=target(m,k);assert (d/'started').exists() and not (d/'job.json').exists()
 r=check()
 fds=[]
 for nm in ['.shared-eval-gpu0.lock','.worker-gpu0.lock']:
  fd,=[int(x.name) for x in Path('/proc/self/fd').iterdir() if x.is_symlink() and x.resolve()==B/nm]
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);fds.append(fd)
 assert p.n.free()
 cmd=command(m,k);save(d/'job.json',dict(cmd=cmd,checkpoint=r['checkpoint'][m]))
 subprocess.run(cmd,cwd=L,env=p.n.env,pass_fds=tuple(fds),check=True)
 validate(m,k);analyze()
if __name__=='__main__':
 if sys.argv[1]=='check':
  check()
  for m in ['C7','S7']:
   for c in ['default','redBlock']:
    ref=p.old[m,c];print(m,c,p.validate(m,c,Path(ref['source']),ref['checkpoint']).sum())
  analyze()
 elif sys.argv[1]=='report':analyze()
 else:execute(sys.argv[1],int(sys.argv[2]))
