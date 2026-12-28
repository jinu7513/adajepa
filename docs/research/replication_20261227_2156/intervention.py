from common27 import *
import protocol as p,pickle
def launch(seed,arm,test=False):
 root=O/(('engineering_gpu' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'engineering') if test else 'intervention')/str(seed)/arm
 cp=path('S7')/'checkpoints/model_5.pth'
 sig=ident([sha(cp),sha(M/'paired27.py'),sha(M/'p2_design.json'),sha(L/'planning/cem.py'),arm,seed,test])
 if (root/'valid.json').exists():
  assert read(root/'valid.json')['sig']==sig
  return root
 root.mkdir(exist_ok=False,parents=True)
 cmd=p.ev.base.command(str(path('S7')),'redBlock',100,root)
 cmd[1:2]=[str(M/'paired27.py'),arm]
 repl={'seed':str(seed),'planner.adapt.steps':'0','planner.adapt.lr':'0.0'}
 if test:
  data=pickle.load(open(p.ev.base.TARGETS,'rb'))
  data['segments']=[t for t in data['segments'] if t['ep_idx']==read(M/'render_check.json')['source']][:1]
  target=root/'single.pkl';pickle.dump(data,open(target,'wb'))
  repl.update({'eval_data_path':str(target),'n_evals':'1','n_plot_samples':'1','planner.max_iter':'2','planner.sub_planner.num_samples':'8','planner.sub_planner.topk':'3','planner.sub_planner.opt_steps':'2'})
  if os.environ.get('CUDA_VISIBLE_DEVICES'):
   for key in ['planner.sub_planner.num_samples','planner.sub_planner.topk','planner.sub_planner.opt_steps']:repl.pop(key)
 cmd=[v.split('=')[0]+'='+repl[v.split('=')[0]] if v.split('=')[0] in repl else v for v in cmd]
 if test and not any(x.startswith('n_plot_samples=') for x in cmd):cmd.append('n_plot_samples=1')
 env=dict(os.environ,PB_OUT=str(root),PB_CP=sha(cp),DATASET_DIR=p.n.env['DATASET_DIR'],WANDB_MODE='offline')
 save(root/'cmd.json',cmd)
 with open(root/'log','w') as f:subprocess.run(cmd,cwd=L,env=env,stdout=f,stderr=f,check=True)
 assert read(root/'immutable.json')['same']
 tr=read(root/'trace.json');ex=read(root/'execution.json')
 assert len(tr)==len(ex)*(2 if test else 10) and len({r['task'] for r in ex})==(1 if test else 50)
 assert arm=='replacement' or not any(t['difference'] for t in tr)
 if arm!='native':
  a=root.parent/'native'
  def equal(x,y):
   if isinstance(x,dict):
    assert x.keys()==y.keys()
    for k in x:equal(x[k],y[k])
   else:np.testing.assert_array_equal(np.asarray(x),np.asarray(y))
  equal(*[pickle.load(open(q/'plan_targets.pkl','rb')) for q in (a,root)])
  if arm=='sham':assert tr==read(a/'trace.json') and ex==read(a/'execution.json')
  else:
   def initial(ts):return [t['candidates'] for t in ts if t['iteration']==0 and t['step']==0]
   assert initial(tr)==initial(read(a/'trace.json'))
 save(root/'valid.json',dict(sig=sig,passed=True))
 return root
def run(test):
 lockplan();design=read(M/'p2_design.json')
 assert read(M/'render_check.json')['passed'] and design['design']=='estimation only'
 assert design['tasks']==sha(M/'p2_tasks.csv') and design['sampler']==sha(p.ev.base.TARGETS)
 for seed in ([994] if test else range(100,105)):
  for arm in ['native','sham','replacement']:launch(seed,arm,test)
 if test:return
 out=[]
 for t in rows(M/'p2_tasks.csv'):
  base=O/'intervention'/t['seed']
  def fetch(arm,file):return [r for r in read(base/arm/(file+'.json')) if r['task']==int(t['task'])]
  a,b=[fetch(k,'execution') for k in ['native','replacement']]
  dif=next((i for i,(x,y) in enumerate(zip(a,b)) if x['actions']!=y['actions']),None)
  rank=next(((r['step'],r['iteration']) for r in fetch('replacement','trace') if r['difference']),None)
  out.append(dict(**t,native=a[-1]['success'],replacement=b[-1]['success'],first_rank=rank,first_exec=dif,xy_native=a[-1]['xy'],xy_replacement=b[-1]['xy'],angle_native=a[-1]['angle'],angle_replacement=b[-1]['angle']))
 write(M/'intervention_tasks.csv',out)
 w=weights([t['episode'] for t in out]);v=np.array([r['replacement']-r['native'] for r in out]);lo,hi=ci(w@v)
 save(M/'p2_result.json',dict(design='estimation only',pairs=len(v),delta=v.mean(),wins=int(sum(v>0)),losses=int(sum(v<0)),lo=lo,hi=hi,halfwidth=(hi-lo)/2))
if __name__=='__main__':
 run(True)
 if 'test' not in sys.argv:run(False)
