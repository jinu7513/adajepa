import json
import hydra
import pytest
from scripts.factorial16 import ROOT
from scripts.deploy_factorial16_all import command, identity, result

@pytest.mark.parametrize('planner',['cem','gd'])
@pytest.mark.parametrize('color',['default','redBlock'])
def test_rejected_model_gets_same_deployment_budget(tmp_path,planner,color):
    record={'selected_epoch':None,'checkpoint_metrics':{'5':{'sha256':'testhash'}}}
    p=tmp_path/'selection.json';p.write_text(json.dumps(record))
    row=dict(id='C1',output=str(tmp_path),evaluation_seed=100,evaluation_episodes_per_color=50,evaluation_targets_sha256='targets')
    cmd=command(row,planner,color,tmp_path/'eval')
    with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'),version_base='1.1'):
        cfg=hydra.compose(config_name=cmd[3],overrides=cmd[4:])
    assert cfg.model_epoch==5 and cfg.n_evals==50 and cfg.seed==100
    assert cfg.planner.max_iter==20 and cfg.planner.sub_planner.horizon==25
    assert cfg.planner.adapt.steps==1 and cfg.planner.adapt.lr==.0005
    assert cfg.planner.adapt.finetune_encoder is False
    assert cfg.planner.adapt.pair_episode_rng is True
    assert cfg.planner.sub_planner.opt_steps==(100 if planner=='gd' else 10)
    assert (cfg.env_kwargs_override.color if cfg.env_kwargs_override else None)==('Red' if color=='redBlock' else None)
    assert identity(row,planner,color)['original_gate_passed'] is False
    assert json.loads(p.read_text())==record

def test_untrained_is_pending_not_zero(tmp_path):
    row=dict(id='D4',output=str(tmp_path))
    values,path,gate=result(row,'cem','default')
    assert values is None and path is None and gate=='waiting_for_training_and_selection'
