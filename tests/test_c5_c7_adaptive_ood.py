import json
import hydra
import pytest
from scripts.factorial16 import ROOT
from scripts.eval_c5_c7_adaptive_ood import command, identity

@pytest.mark.parametrize('condition',['redBlock','snp5','L'])
@pytest.mark.parametrize('adaptive',[False,True])
def test_same_conditions_and_only_adaptation_toggle(tmp_path,condition,adaptive):
    row=dict(id='C5',output=str(tmp_path),evaluation_seed=100,evaluation_episodes_per_color=50,evaluation_targets_sha256='targets')
    (tmp_path/'selection.json').write_text(json.dumps(dict(selected_epoch=5,checkpoint_metrics={'5':{'sha256':'checkpoint'}})))
    cmd=command(row,condition,adaptive,tmp_path/'eval')
    with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'),version_base='1.1'):
        cfg=hydra.compose(config_name=cmd[3],overrides=cmd[4:])
    assert cfg.model_epoch==5 and cfg.n_evals==50 and cfg.seed==100
    assert cfg.planner.max_iter==20 and cfg.planner.sub_planner.horizon==25
    assert cfg.planner.sub_planner.opt_steps==10
    assert cfg.planner.adapt.steps==(1 if adaptive else 0)
    assert cfg.planner.adapt.lr==(.0005 if adaptive else 0)
    assert not cfg.planner.adapt.finetune_encoder and cfg.planner.adapt.finetune_predictor
    assert cfg.planner.adapt.last_layer_only and cfg.planner.adapt.pair_episode_rng
    if condition=='redBlock':assert cfg.env_kwargs_override.color=='Red'
    else:assert cfg.env_kwargs_override is None
    if condition=='snp5':assert cfg.ood_corruption=='snp5' and cfg.ood_level==.05 and cfg.corruption_seed==20261126
    if condition=='L':assert cfg.eval_data_path.endswith('L_segments.pkl')
    other=command(row,condition,not adaptive,tmp_path/'eval')
    strip=lambda c:[x for x in c if not x.startswith(('planner.adapt.steps=','planner.adapt.lr='))]
    assert strip(cmd)==strip(other)
    ident=identity(row,condition,adaptive)
    assert ident['adaptive']==adaptive and ident['episodes']==50
