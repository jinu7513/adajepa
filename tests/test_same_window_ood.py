import json
import hydra
import pytest
from scripts.same_window_ood import cmd,complete_outcomes
from scripts.factorial16 import ROOT
from scripts.eval_baseline_shape_noise import target

@pytest.mark.parametrize('condition',['snp5','L','snp1'])
def test_s7_uses_matched_native_evaluation_protocol(tmp_path,condition):
 row=dict(id='S7',output=str(tmp_path/'S7'),evaluation_seed=100,evaluation_episodes_per_color=50)
 command=cmd(row,condition,tmp_path/'output')
 with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'),version_base='1.1'):
  cfg=hydra.compose(config_name=command[3],overrides=command[4:])
 assert cfg.ckpt_base_path==row['output'] and cfg.model_epoch==5
 assert cfg.n_evals==50 and cfg.seed==100 and cfg.eval_data_path==str(target(condition))
 assert cfg.planner.adapt.finetune_encoder is False and cfg.planner.adapt.finetune_predictor is True
 assert cfg.planner.adapt.steps==1 and cfg.planner.adapt.lr==.0005
 assert cfg.planner.max_iter==20 and cfg.planner.sub_planner.horizon==25
 assert cfg.planner.sub_planner.num_samples==200 and cfg.planner.sub_planner.opt_steps==10
 if condition.startswith('snp'):assert cfg.ood_corruption==condition and cfg.corruption_seed==20261126
 else:assert cfg.ood_corruption is None

def logs(path,last_steps,final_rate):
 rows=[]
 for i in range(50):
  for step in range(1,(last_steps if i==49 else 1)+1):rows.append(dict(sample_idx=i,step=step,success=i<49))
 (path/'per_iter_logs.json').write_text('\n'.join(json.dumps(r) for r in rows))
 (path/'logs.json').write_text(json.dumps({'final_eval/success_rate':final_rate})+'\n')

def test_rejects_incomplete_final_task_even_if_50_ids_exist(tmp_path):
 logs(tmp_path,1,.98);assert complete_outcomes(tmp_path) is None
 logs(tmp_path,20,.98);assert sum(complete_outcomes(tmp_path).values())==49

def test_rejects_final_summary_mismatch(tmp_path):
 logs(tmp_path,20,1.);assert complete_outcomes(tmp_path) is None
