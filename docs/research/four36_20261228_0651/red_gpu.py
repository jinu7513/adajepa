from study import *
import tempfile
if __name__=='__main__':
 assert os.environ['CUDA_VISIBLE_DEVICES']==p.n.UUID and os.environ['ADAJEPA_QUEUE_OWNS_GPU']=='1'
 assert all(B/f'.{s}-gpu0.lock' in [f.resolve() for f in Path('/proc/self/fd').iterdir() if f.is_symlink()] for s in ['shared-eval','worker'])
 import torch,plan
 assert torch.cuda.is_available()
 m='S7';k='redBlock';ref=refs[m,0,k]
 assert sha(cp(m))==ref['checkpoint']
 def probe(self):
  t=pickle.load(open(Path(ref['source'])/'plan_targets.pkl','rb'))
  for nm in ['obs_0','obs_g']:
   for f,z in getattr(self,nm).items():assert np.array_equal(z,t[nm][f][:1])
  q=self.planner
  a,_=q.plan(self.obs_0,self.obs_g)
  expected=read(home/'parity.json')['archived']
  actual=[q._records[0][s] for s in ['fresh_feedback_mse_before_update','executed_action_rms','adajepa/pred_loss','feedback_mse_after_update']]
  obj=dict(matrix=frozen()['matrix_hash'],expected=expected,actual=actual,device=torch.cuda.get_device_name(),time=stamp())
  if not np.allclose(expected,actual,rtol=1e-5,atol=1e-6):
   save(O/'four36_trace_difference.json',obj);raise ValueError('GPU Red trace difference')
  save(O/'four36_red_gpu.json',obj)
  return {}
 plan.PlanWorkspace.perform_planning=probe
 with tempfile.TemporaryDirectory(dir=O) as d:
  os.chdir(d);c=cfg(m,0,k);c.update(saved_folder=d,n_evals=1);c['planner']['max_iter']=1
  plan.planning_main(c);os.chdir(home)
