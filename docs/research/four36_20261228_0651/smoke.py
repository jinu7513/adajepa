from study import *
import tempfile,torch
def smoke():
 import plan
 from planning.cem import CEMPlanner
 orig=CEMPlanner.plan
 log=[];cost=[]
 def wrap(self,*args,**kw):
  fn=self.objective_fn
  def trace(*a,**k):
   x=fn(*a,**k);cost.extend(x.detach().cpu().flatten().tolist());return x
  self.objective_fn=trace
  try:return orig(self,*args,**kw)
  finally:self.objective_fn=fn
 CEMPlanner.plan=wrap
 def probe(self):
  rgb=[255,0,0] if k=='redBlock' else list(bytes.fromhex(palette[k][1:]))
  for z in [self.obs_0,self.obs_g]:assert (z['visual']==rgb).all(-1).any()
  q=self.planner
  extract=q._extract_adajepa_data
  feedback=[]
  def checked(obs,actions,idx):
   x=np.asarray(obs["visual"])
   assert ((x==rgb).all(-1).reshape(x.shape[1],-1).any(1)).all()
   feedback.append(x.shape[1])
   return extract(obs,actions,idx)
  q._extract_adajepa_data=checked
  original=self.wm.encoder.forward
  def repeated(x):
   if len(x)==200 and torch.equal(x,x[:1].expand_as(x)):
    return original(x[:1]).expand(200,-1,-1).contiguous()
   return original(x)
  self.wm.encoder.forward=repeated
  def once():
   cost.clear();feedback.clear()
   a,_=q.plan(self.obs_0,self.obs_g)
   assert feedback and torch.isfinite(a).all() and len(cost)==2000 and np.isfinite(cost).all()
   r=q._records[0]
   assert all(torch.equal(x,y) for x,y in q.adajepa_trainer._snapshot)
   return np.array(cost+[r[s] for s in ['fresh_feedback_mse_before_update','executed_action_rms','adajepa/pred_loss','feedback_mse_after_update']])
  x=once();assert np.isfinite(x).all()
  if k=='redBlock':
   d=Path(refs[m,0,k]['source']);t=pickle.load(open(d/'plan_targets.pkl','rb'))
   for nm in ['obs_0','obs_g']:
    for f,z in getattr(self,nm).items():assert np.array_equal(z,t[nm][f][:1])
    setattr(self,nm,{f:z[:1] for f,z in t[nm].items()})
   np.testing.assert_allclose(once(),x,atol=1e-6,rtol=1e-5)
   row=json.loads((d/'per_iter_logs.json').open().readline())
   assert row['sample_idx']==0 and row['step']==1
   save(home/'parity.json',dict(cpu=x[-4:].tolist(),archived=[row[s] for s in ['fresh_feedback_mse_before_update','executed_action_rms','adajepa/pred_loss','feedback_mse_after_update']],cost_replay='2000 matched on CPU with archived targets'))
  log.append(dict(model=m,color=k,min_cost=x[:-4].min(),max_cost=x[:-4].max(),loss=x[-2],feedback_frames=feedback[0]))
  return {}
 plan.PlanWorkspace.perform_planning=probe
 for m,k in ([('S7','redBlock')] if sys.argv[1]=='Red' else [(sys.argv[1],k) for k in palette]):
  with tempfile.TemporaryDirectory(dir=O) as d:
   os.chdir(d);c=json.loads(json.dumps(cfg(m,0,k)));c['saved_folder']=d;c['n_evals']=1;c['planner']['max_iter']=1
   plan.planning_main(c);os.chdir(home)
  print(log[-1])
 write(home/('smoke_'+sys.argv[1]+'.csv'),log)
if __name__=='__main__':smoke()
