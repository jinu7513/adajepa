from common01 import *
sys.path.insert(0,str(Z))
import numpy as np,torch,plan
import datasets.point_maze_dset as dm
def load(self,idx):
 im=torch.from_numpy(np.load(self.data_path/f'colors/default/episode_{idx:04}.npy'))
 return self.transform(im.permute(0,3,1,2).float()/255) if self.use_preprocessed else im
for obj in vars(dm).values():
 if isinstance(obj,type) and hasattr(obj,'_load_episode_visual_tensor'):obj._load_episode_visual_tensor=load
def tasks(seed):
 q=plan.PlanWorkspace.__new__(plan.PlanWorkspace)
 q.eval_seed=[seed*n+1 for n in range(50)]
 plan.POINT_MAZE_MEDIUM_HARD_MIN_DIST=3.000001
 x,y=q._sample_point_maze_hard_states()
 dist=np.linalg.norm(np.rint(x[:,:2])-np.rint(y[:,:2]),axis=1)
 assert (dist>3).all()
 if seed==100:
  for v,k in [(x,'start'),(y,'goal')]:np.testing.assert_array_equal(v,[r[k] for r in get(Q/'tasks.json')[50:]])
 return [dict(seed=seed,task=j,source=u,start=a.tolist(),goal=b.tolist(),distance=float(s)) for j,(u,a,b,s) in enumerate(zip(q.eval_seed,x,y,dist))]
def run(name,mode,seed,smoke):
 assert mode in targets and seed in seeds and name in ('release','D0')
 a=tasks(seed);c=settings(mode,seed)
 out=result(name,mode,seed) if not smoke else Path(os.environ['SMOKE01'])
 ck=checkpoint(name)
 if smoke:
  c.update(n_evals=1);c['planner']['max_iter']=1
  if name=='D0':ck=F/'smoke/D0/checkpoints/model_1.pth'
 else:
  assert torch.cuda.is_available() and os.environ['ADAJEPA_QUEUE_OWNS_GPU']=='1'
  assert a==[x for x in get(E/'tasks.json') if x['seed']==seed]
  if name=='D0':assert get(output/'D0/complete.json')['sha256']==sha(ck)
  else:assert get(Q/'released_trial.json')['model']==sha(ck)
 os.chdir(out);c.update(saved_folder=str(out))
 # Use the original direct model and dataset configuration for BOTH checkpoints.
 orig=plan.load_ckpt
 def substitute(path,device):
  assert path==checkpoint('release')
  x=orig(ck,device);assert x['epoch']==(1 if smoke and name=='D0' else 20)
  assert all(k in x for k in ('action_encoder','proprio_encoder','encoder','predictor','decoder'))
  return x
 plan.load_ckpt=substitute
 capture=[];origplan=plan.PlanWorkspace.perform_planning
 def measure(self):
  assert self.frameskip==5 and self.planner.n_taken_actions==1
  n=len(self.eval_seed);assert self.eval_seed==[r['source'] for r in a[:n]]
  table=read(Q/'strict_render.csv')
  for attr,obs,k in [(self.state_0,self.obs_0,'start'),(self.state_g,self.obs_g,'goal')]:
   np.testing.assert_array_equal(attr,[r[k] for r in a[:n]])
   for j,x in enumerate(obs['visual'][:,0]):
    h=hashlib.sha256(x.tobytes()).hexdigest()
    if seed==100:assert h==table[j][k+'_default'],(j,k,h)
    a[j][k+'_hash']=h
  original=self.evaluator.eval_actions
  def track(actions,action_len=None,**kw):
   z=original(actions,action_len,**kw)
   if kw.get('filename')=='output_final':
    length=np.where(np.isfinite(action_len),action_len,c['planner']['max_iter']).astype(int)
    assert (length>=1).all() and (length<=c['planner']['max_iter']).all()
    final=z[3][np.arange(n),length*5]
    d=np.linalg.norm(final[:,:2]-self.state_g[:,:2],axis=1)
    assert np.isfinite(d).all() and np.array_equal(d<.5,z[1])
    for j,b in enumerate(z[1]):capture.append(dict(**a[j],success=int(b),xy=float(d[j]),iterations=int(length[j])))
   return z
  self.evaluator.eval_actions=track
  return origplan(self)
 plan.PlanWorkspace.perform_planning=measure
 save(out/'protocol.json',dict(config=c,checkpoint=str(ck),digest=sha(ck),smoke=smoke))
 logs=plan.planning_main(c)
 assert len(capture)==c['n_evals'] and np.isclose(np.mean([v['success'] for v in capture]),logs['final_eval/success_rate'])
 if mode=='adaptive':
  logs=[json.loads(v) for v in Path('per_iter_logs.json').read_text().splitlines()]
  assert len(logs)==len(read(Path('adajepa_losses.csv')))==sum(v['iterations'] for v in capture)
  for j,r in enumerate(capture):
   b=[v for v in logs if v['sample_idx']==j]
   assert [t['step'] for t in b]==list(range(1,r['iterations']+1)) and int(b[-1]['success'])==r['success']
   assert np.isfinite([t['adajepa/pred_loss'] for t in b]).all()
 save(out/'outcomes.json',capture)
if __name__=='__main__':
 if sys.argv[1]=='tasks':save(E/'tasks.json',[x for s in seeds for x in tasks(s)])
 else:run(sys.argv[1],sys.argv[2],int(sys.argv[3]),'SMOKE01' in os.environ)
