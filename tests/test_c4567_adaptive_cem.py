import hydra
import pytest
from scripts.factorial16 import ROOT
from scripts.eval_c4567_adaptive_cem import command

@pytest.mark.parametrize('color',['default','redBlock'])
def test_cem_off_matched_budget(tmp_path,color):
    row=dict(output=str(tmp_path),evaluation_seed=100,evaluation_episodes_per_color=50)
    cmd=command(row,color,tmp_path/'off')
    with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'),version_base='1.1'):
        cfg=hydra.compose(config_name=cmd[3],overrides=cmd[4:])
    assert cfg.planner.adapt.steps==0 and cfg.planner.adapt.lr==0
    assert cfg.planner.max_iter==20 and cfg.planner.sub_planner.horizon==25
    assert cfg.planner.sub_planner.opt_steps==10 and cfg.n_evals==50
    assert cfg.planner.adapt.pair_episode_rng and not cfg.planner.adapt.finetune_encoder
    assert (cfg.env_kwargs_override.color if cfg.env_kwargs_override else None)==('Red' if color=='redBlock' else None)
