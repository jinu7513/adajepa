import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC=importlib.util.spec_from_file_location('deployment_seeds',Path(__file__).resolve().parents[1]/'scripts/pusht_ood_deployment_seeds.py')
m=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(m)

class DeploymentSeedsTests(unittest.TestCase):
    def fixture(self, path, bad=None):
        rows=[]
        for i in range(50):
            for step in range(1,(20 if i%2 else 3)+1):
                rows.append(dict(sample_idx=i,step=step,success=(i%2==0 and step==3)))
        if bad=='missing':rows=[r for r in rows if r['sample_idx']!=49]
        if bad=='premature':rows=[r for r in rows if not(r['sample_idx']==49 and r['step']==20)]
        if bad=='gap':rows=[r for r in rows if not(r['sample_idx']==1 and r['step']==5)]
        if bad=='after_success':rows.append(dict(sample_idx=0,step=4,success=True))
        (path/'per_iter_logs.json').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        (path/'logs.json').write_text(json.dumps({'final_eval/success_rate':.9 if bad=='summary' else .5})+'\n')
    def test_terminal_success_and_budget_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.fixture(p);self.assertEqual(sum(m.terminal_outcomes(p).values()),25)
    def test_invalid_completions_rejected(self):
        for bad in ['missing','premature','gap','summary','after_success']:
            with self.subTest(bad=bad),tempfile.TemporaryDirectory() as d:
                p=Path(d);self.fixture(p,bad)
                with self.assertRaises(ValueError):m.terminal_outcomes(p)
    def test_immutable_preserves_original(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'p.json';m.immutable(p,{'seed':100});m.immutable(p,{'seed':100})
            before=p.read_bytes()
            with self.assertRaises(RuntimeError):m.immutable(p,{'seed':101})
            self.assertEqual(before,p.read_bytes())
    def test_task_schedule_matches_native_and_overlap_is_visible(self):
        ids=[m.task_indices(1000,s) for s in m.SEEDS]
        self.assertEqual(ids[0][:5],[149,470,465,974,789])
        self.assertTrue(all(len(set(x))==50 for x in ids))
        self.assertEqual(len(set(sum(ids,[]))),230)
        self.assertEqual(ids,[m.task_indices(1000,s) for s in m.SEEDS])
    def test_command_is_fixed_checkpoint_eval_only(self):
        for seed in m.SEEDS:
            for color in m.COLORS:
                c=m.command('/existing/C7',color,seed,'/new/output')
                self.assertEqual(c[1],'plan.py');self.assertIn('model_epoch=5',c)
                self.assertIn('planner.adapt.finetune_encoder=false',c)
                self.assertIn('+planner.adapt.pair_episode_rng=true',c)
                self.assertIn('planner.adapt.steps=1',c)
                self.assertNotIn('train.py',c)
                self.assertIn('env_kwargs_override=null',c)
                self.assertIn(f'eval_data_path={m.target(color)}',c)
                if color.startswith('snp'):
                    self.assertIn('+corruption_seed=20261126',c)
                    self.assertIn(f'ood_corruption={color}',c)
                else:
                    self.assertFalse(any(x.startswith('ood_corruption=') for x in c))
    def test_unregistered_condition_seed_rejected(self):
        for seed,color in [(0,'snp1'),(105,'L'),(101,'redBlock')]:
            with self.assertRaises(ValueError):m.command('a',color,seed,'b')
    def test_queue_requires_owned_admission(self):
        with tempfile.TemporaryDirectory() as d,patch.object(m,'DEST',Path(d)),patch.dict(os.environ,{},clear=True):
            m.save(Path(d)/'protocol.json',{'cells':[{'id':'x'}]})
            with self.assertRaisesRegex(RuntimeError,'Exclusive queue'):m.run('x')
    def test_registration_only_new_seeds_and_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/'dest';q=Path(d)/'queue';dest.mkdir();q.mkdir()
            runner=dest/'runner.py';runner.write_text('pass\n')
            cells=[dict(id=f'{s}_{model}_{c}',output=str(dest/f'{s}_{model}_{c}')) for s in m.SEEDS[1:] for model in m.MODELS for c in m.COLORS]
            m.save(dest/'protocol.json',dict(runner_sha256=m.digest(runner),cells=cells))
            with patch.object(m,'DEST',dest),patch.object(m,'QUEUE',q):
                jobs=m.register();self.assertEqual(jobs,m.register());self.assertEqual(len(jobs),48)
                self.assertTrue(all(j['env']['ADAJEPA_QUEUE_OWNS_GPU']=='1' for j in jobs))
                self.assertFalse(any('train.py' in j['command'] for j in jobs))

if __name__=='__main__':unittest.main()
