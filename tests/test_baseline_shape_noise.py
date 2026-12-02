import json
import hydra
import pytest
from scripts.factorial16 import ROOT,TARGETS
from scripts.eval_baseline_shape_noise import command,target


@pytest.mark.parametrize('condition',['clean','snp1','snp5','L'])
@pytest.mark.parametrize('id',['D0','C0'])
def test_fixed_baseline_does_not_change_selection(tmp_path,id,condition):
    selection=json.dumps({'selected_epoch':None if id=='D0' else 5})
    (tmp_path/'selection.json').write_text(selection)
    row=dict(id=id,output=str(tmp_path),evaluation_seed=100,evaluation_episodes_per_color=50)
    cmd=command(row,condition,tmp_path/'out')
    with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'),version_base='1.1'):
        cfg=hydra.compose(config_name=cmd[3],overrides=cmd[4:])
    assert (tmp_path/'selection.json').read_text()==selection
    assert cfg.model_epoch==5 and cfg.n_evals==50 and cfg.seed==100
    assert cfg.eval_data_path==str(target(condition))
    assert cfg.planner.adapt.finetune_encoder is False
    assert cfg.planner.adapt.steps==1 and cfg.planner.adapt.lr==.0005
    assert cfg.planner.adapt.pair_episode_rng is True
    assert cfg.planner.max_iter==20 and cfg.planner.sub_planner.horizon==25
    if condition.startswith('snp'):
        assert cfg.ood_corruption==condition and cfg.corruption_seed==20261126
    else:assert cfg.ood_corruption is None
