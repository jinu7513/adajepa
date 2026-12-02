import json
import hydra
import pytest
import torch
from scripts.adaptation_gain import off_command
from scripts.factorial16 import ROOT
from scripts.probe_adaptation_gain import split_segments


@pytest.mark.parametrize('planner',['cem','gd'])
@pytest.mark.parametrize('color',['default','redBlock'])
def test_off_preserves_production_budget(tmp_path,planner,color):
    (tmp_path/'selection.json').write_text(json.dumps({'selected_epoch':5}))
    row=dict(output=str(tmp_path),evaluation_seed=100,evaluation_episodes_per_color=50)
    cmd=off_command(row,color,planner,tmp_path/'off')
    with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'),version_base='1.1'):
        cfg=hydra.compose(config_name=cmd[3],overrides=cmd[4:])
    assert cfg.planner.adapt.steps==0 and cfg.planner.adapt.lr==0
    assert cfg.planner.adapt.finetune_encoder is False
    assert cfg.planner.adapt.pair_episode_rng is True
    assert cfg.planner.max_iter==20 and cfg.planner.sub_planner.horizon==25
    assert cfg.n_evals==50 and cfg.seed==100
    assert cfg.planner.sub_planner.opt_steps==(100 if planner=='gd' else 10)


def test_query_transitions_never_enter_support():
    obs={'visual':torch.arange(11).reshape(1,11,1)}
    acts=torch.arange(11).reshape(1,11,1)
    support,sa,query,qa=split_segments(obs,acts)
    assert support['visual'].flatten().tolist()==list(range(6))
    assert query['visual'].flatten().tolist()==list(range(5,11))
    assert set(sa.flatten().tolist()).isdisjoint(qa.flatten().tolist())
    assert sa.flatten().tolist()==list(range(5))
    assert qa.flatten().tolist()==list(range(5,10))
