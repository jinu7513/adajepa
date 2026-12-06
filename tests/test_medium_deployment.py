import importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('medium_deployment',Path(__file__).parents[1]/'scripts/medium_deployment.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class DeploymentTests(unittest.TestCase):
 def test_absolute_model_root_and_scope(self):
  a=m.arguments('S7','redBlock',Path('/tmp/example'))
  self.assertIn('ckpt_base_path='+str(m.LIVE/'outputs/epochs20/S7'),a)
  self.assertIn('n_evals=50',a);self.assertIn('model_epoch=20',a)
  self.assertFalse(any('planner.' in x or 'objective.' in x for x in a))
 def test_terminal_validation(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);rows=[dict(sample_idx=i,step=1,success=True) for i in range(50)]
   (p/'per_iter_logs.json').write_text('\n'.join(map(json.dumps,rows)))
   (p/'logs.json').write_text(json.dumps({'final_eval/success_rate':1}))
   self.assertEqual(m.terminal(p),50)
   for bad in [rows[:-1],rows+[rows[0]],rows[:-1]+[dict(sample_idx=49,step=1,success=False)]]:
    (p/'per_iter_logs.json').write_text('\n'.join(map(json.dumps,bad)))
    with self.assertRaises(ValueError):m.terminal(p)
 def test_immutable_preserves_previous(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'p.json';m.immutable(p,{'a':1});m.immutable(p,{'a':1})
   with self.assertRaises(RuntimeError):m.immutable(p,{'a':2})
   self.assertEqual(m.read(p),{'a':1})
 def test_registration_pilot_dependency_and_priority(self):
  with tempfile.TemporaryDirectory() as d,patch.object(m,'DEST',Path(d)/'dest'),patch.object(m,'QUEUE',Path(d)/'queue'):
   m.DEST.mkdir();(m.DEST/'runner.py').write_text('test')
   cells=[dict(id=f'medium_deploy_{model}_{color}',output=str(m.DEST/model/color)) for model in m.MODELS for color in ['default','redBlock']]
   m.save(m.DEST/'protocol.json',dict(cells=cells,runner_sha256=m.digest(m.DEST/'runner.py')));m.save(m.DEST/'preflight.json',dict(state='passed'))
   m.register();m.register();jobs=m.read(m.QUEUE/'medium_deployment_jobs.json')
   self.assertEqual(len(jobs),12);self.assertEqual(jobs[0]['depends'],[])
   self.assertTrue(all(j['depends']==[jobs[0]['id']] for j in jobs[1:]));self.assertTrue(all(j['priority']<200 for j in jobs))
   self.assertTrue(all(j['env']['ADAJEPA_QUEUE_OWNS_GPU']=='1' for j in jobs))
if __name__=='__main__':unittest.main()
