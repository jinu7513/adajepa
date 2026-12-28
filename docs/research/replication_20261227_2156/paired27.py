from common27 import *
import torch,inspect,textwrap,pygame
from env.pusht.pusht_env import PushTEnv
import planning.cem as cem
from planning.adajepa_mpc import AdaJEPAMPCPlanner as MPC
from planning.evaluator import PlanEvaluator
def paired(env,red):
 def physics():
  return tuple((tuple(b.position),tuple(b.velocity),b.angle,b.angular_velocity,tuple(b.force),b.torque) for b in (env.agent,env.block)),env.n_contact_points
 a=physics();old=[(s,s.color) for s in env.block.shapes]
 try:
  for s,c in old:
   assert tuple(c)[:3]==(255,0,0)
   s.color=pygame.Color('LightSlateGray')
  default=env._render_frame('rgb_array')
 finally:
  for s,c in old:s.color=c
 assert physics()==a and np.array_equal(red,env._render_frame('rgb_array'))
 return default
def wrap(fn):
 def run(self,*a,**kw):
  result=fn(self,*a,**kw);obs=result[0]
  obs['paired']=paired(self,obs['visual'])
  return result
 return run
def smoke():
 from env.pusht.pusht_wrapper import PushTWrapper
 import pickle
 s=pickle.load(open(Path.home()/'adajepa-experiments/data/pushobj_eval/val_T/plan_targets.pkl','rb'))['segments']
 exclude={int(r['episode']) for r in rows(M/'p2_tasks.csv')}
 v=next(t for t in s if t['ep_idx'] not in exclude)
 state=np.r_[v['states'][0],[0.,0.]];a=PushTWrapper(color='Red');b=PushTWrapper()
 for env in [a,b]:env.update_env(dict(shape=v['shape']))
 for i,act in enumerate([None,*v['actions']]):
  def step(e):return e.prepare(1,state)[0] if act is None else e.step(act/100.)[0]
  red=step(a);default=step(b)
  assert np.array_equal(paired(a,red['visual']),default['visual']) and np.array_equal(red['proprio'],default['proprio'])
  assert a.n_contact_points==b.n_contact_points
 save(M/'render_check.json',dict(frames=i+1,source=int(v['ep_idx']),passed=True,renderer=sha(L/'env/pusht/pusht_env.py')))
def tdigest(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def score(self,obs,trans,act,pred,goal,step,iteration):
 native=self.objective_fn(pred,goal,step=step)
 use=arm!='native';y=pred['visual']
 if use:
  alt=dict(trans)
  if arm=='replacement':
   x=self.preprocessor.transform_obs_visual(obs['paired']).to(y.device)
   alt['visual']=x.expand_as(trans['visual'])
  with torch.no_grad():z=self.wm.rollout(obs_0=alt,act=act)[0]['visual']
  if arm=='sham':assert torch.equal(y,z)
  hybrid=y+((z-z.mean(0,keepdim=True))-(y-y.mean(0,keepdim=True)))
  if arm=='sham':assert torch.equal(hybrid,y)
  score0=self.objective_fn(dict(pred,visual=hybrid),goal,step=step)
 else:score0=native
 order=torch.argsort(score0);orig=torch.argsort(native)
 trace.append(dict(task=sample,step=step,iteration=iteration,rank=tdigest(order),candidates=tdigest(act),difference=int((order!=orig).sum()),top=int(order[0]!=orig[0])))
 return score0
def install():
 for k in ('reset','step'):setattr(PushTEnv,k,wrap(getattr(PushTEnv,k)))
 fn=cem.CEMPlanner.plan;src=textwrap.dedent(inspect.getsource(fn));token='self.objective_fn(i_z_obses, cur_z_obs_g, step=step)'
 assert src.count(token)==1
 scope=dict(fn.__globals__,score=score)
 exec(src.replace(token,'score(self,obs_0,cur_trans_obs_0,action,i_z_obses,cur_z_obs_g,step,i)'),scope)
 cem.CEMPlanner.plan=scope['plan']
 old=MPC._plan_single
 def single(self,*a,**kw):
  global sample
  sample=self._sample_idx;result=old(self,*a,**kw)
  save(root/'trace.json',trace);save(root/'execution.json',execution)
  return result
 MPC._plan_single=single
 prev=PlanEvaluator.eval_actions
 def physical(self,actions,*a,**kw):
  result=prev(self,actions,*a,**kw)
  if kw.get('filename','').startswith('plan') and '_s' in kw['filename'] and 'output' not in kw['filename']:
   v=result[-1][0,-1]-self.state_g[0]
   execution.append(dict(task=sample,success=int(result[1][0]),length=actions.shape[1],actions=tdigest(actions),xy=float(np.linalg.norm(v[2:4])),angle=abs(float(np.arctan2(np.sin(v[4]),np.cos(v[4]))))))
  return result
 PlanEvaluator.eval_actions=physical
if __name__=='__main__':
 if sys.argv[1]=='smoke':smoke()
 else:
  arm=sys.argv.pop(1);assert arm in ('native','sham','replacement')
  trace=[];execution=[];root=Path(os.environ['PB_OUT'])
  install()
  exec(compile((Y/'off_plan.py').read_text(),str(Y/'off_plan.py'),'exec'),globals())
