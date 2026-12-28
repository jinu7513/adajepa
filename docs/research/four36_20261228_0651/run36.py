from study import *
import fcntl
def record(a,d,reference=False):
 m,i,k=a
 h=refs[m,i,'redBlock']['checkpoint']
 assert sha(cp(m,i))==h and load(d/'.hydra/config.yaml')==cfg(*a)
 assert ev.base.physical_targets(d/'plan_targets.pkl')==phys
 data=pickle.load(open(d/'plan_targets.pkl','rb'))
 c={'default':'Default','redBlock':'Red'}.get(k,str(k))
 expected=read(home/'images.json')[c]
 assert [hashlib.sha256(data[f]['visual'][j,0].tobytes()).hexdigest() for j in range(50) for f in ['obs_0','obs_g']]==expected
 y=ev.base.terminal_outcomes(d)
 logs=[json.loads(s) for s in (d/'per_iter_logs.json').read_text().splitlines()]
 dist=[r for r in map(json.loads,(d/'logs.json').read_text().splitlines()) if 'mpc/mean_state_dist' in r]
 assert len(logs)==len(dist) and [r['sample_idx'] for r in logs]==sorted(r['sample_idx'] for r in logs)
 last={}
 for r,s in zip(logs,dist):
  j=r['sample_idx']
  if not all(math.isfinite(v) for t in (r,s) for v in t.values() if isinstance(v,float)):raise ValueError(f'nonfinite task {j} replan {r["step"]}')
  assert r['step']==s['step'] and r['success']==bool(s['mpc/success_rate'])
  last[j]=(r['step'],s['mpc/mean_state_dist'])
 config=sha(d/'.hydra/config.yaml')
 return [dict(model=m,seed=i,color=c,**t,task_key=ident([phys,t]),success=int(y[j]),terminal_score=int(y[j]),terminal_state_distance=last[j][1],replans=last[j][0],termination='success' if y[j] else 'timeout',checkpoint=h,config=config,validation='verified',source='reference' if reference else name(*a)) for j,t in enumerate(ev.tasks)]
def execute(a):
 assert a in matrix[8:] and os.environ['CUDA_VISIBLE_DEVICES']==p.n.UUID and os.environ['ADAJEPA_QUEUE_OWNS_GPU']=='1'
 d=root(*a);assert (d/'started').exists() and not (d/'job.json').exists()
 fds=[]
 for nm in ['.shared-eval-gpu0.lock','.worker-gpu0.lock']:
  fd,=[int(x.name) for x in Path('/proc/self/fd').iterdir() if x.is_symlink() and x.resolve()==B/nm]
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);fds.append(fd)
 r=frozen();p.preflight();cell=r['matrix'][matrix.index(a)]
 assert p.n.free() and cell['command']==cmd(*a) and sha(cp(*a[:2]))==cell['checkpoint']
 assert read(home/'configs.json')[name(*a)]==ident(cfg(*a))
 gate=O/'four36_red_gpu.json'
 if not gate.exists():
  assert not (O/'four36_trace_difference.json').exists(),'GPU Red trace under review'
  subprocess.run([sys.executable,str(home/'red_gpu.py')],cwd=M,env=p.n.env,pass_fds=tuple(fds),check=True)
 assert read(gate)['matrix']==r['matrix_hash']
 save(d/'job.json',cell)
 subprocess.run(cmd(*a),cwd=L,env=p.n.env,pass_fds=tuple(fds),check=True)
 tasks=record(a,d);write(d/'tasks.csv',tasks)
 save(d/'verified.json',dict(key=cell['key'],hash=sha(d/'tasks.csv'),count=sum(t['success'] for t in tasks),time=stamp()))
if __name__=='__main__':execute((sys.argv[1],int(sys.argv[2]),int(sys.argv[3])))
