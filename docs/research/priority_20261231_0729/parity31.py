from base31 import *
import tempfile
g=int(sys.argv[1])
if len(sys.argv)==2:
 with lease(g) as opts:subprocess.run([sys.executable,__file__,str(g),'probe'],**opts,check=True)
else:
 assert os.environ['CUDA_VISIBLE_DEVICES']==uuid(g)
 assert all(B/f'.{k}-gpu{g}.lock' in [x.resolve() for x in Path('/proc/self/fd').iterdir() if x.is_symlink()] for k in ['shared-eval','worker'])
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
  obj=dict(matrix=frozen()['matrix_hash'],expected=expected,actual=actual,gpu_uuid=uuid(g),device=torch.cuda.get_device_name(),time=stamp())
  if not np.allclose(expected,actual,rtol=1e-5,atol=1e-6):
   save(work/f'diff{g}.json',obj);raise ValueError('GPU Red trace difference')
  save(work/f'parity{g}.json',obj)
  return {}
 plan.PlanWorkspace.perform_planning=probe
 with tempfile.TemporaryDirectory(dir=O) as d:
  os.chdir(d);c=cfg(m,0,k);c.update(saved_folder=d,n_evals=1);c['planner']['max_iter']=1
  plan.planning_main(c);os.chdir(home)
