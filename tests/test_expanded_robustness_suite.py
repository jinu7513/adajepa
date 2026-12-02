import copy
import json
import hydra
import pytest

from scripts.factorial16 import OUT, ROOT, DATA, active_row, train_command
from scripts.robustness_suite import expanded as suite


@pytest.mark.parametrize('condition', suite.CONDITIONS)
@pytest.mark.parametrize('planner', ['cem', 'gd'])
@pytest.mark.parametrize('adaptive', [False, True])
def test_planner_adaptation_matrix_preserves_paired_task_protocol(tmp_path, condition, planner, adaptive):
    row = dict(id='D0', seed=1, output=str(tmp_path), evaluation_seed=100, evaluation_episodes_per_color=50)
    # A failed gate must still be evaluated at epoch5, without mutating selection.
    selection = dict(selected_epoch=None, checkpoint_metrics={'5': {'sha256': 'checkpoint'}})
    (tmp_path/'selection.json').write_text(json.dumps(selection))
    cmd = suite.command(row, condition, planner, adaptive, tmp_path/'eval')
    with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'), version_base='1.1'):
        cfg = hydra.compose(config_name=cmd[3], overrides=cmd[4:])
    assert cfg.model_epoch == 5 and cfg.n_evals == 50 and cfg.seed == 100
    assert cfg.planner.max_iter == 20 and cfg.planner.sub_planner.horizon == 25
    assert cfg.planner.n_taken_actions == 5
    assert cfg.planner.sub_planner.target == ('planning.gd.GDPlanner' if planner == 'gd' else 'planning.cem.CEMPlanner')
    assert cfg.planner.sub_planner.opt_steps == (100 if planner == 'gd' else 10)
    assert cfg.planner.adapt.steps == int(adaptive)
    assert cfg.planner.adapt.lr == (.0005 if adaptive else 0)
    assert not cfg.planner.adapt.finetune_encoder and cfg.planner.adapt.finetune_predictor
    assert cfg.planner.adapt.last_layer_only and cfg.planner.adapt.pair_episode_rng
    assert cfg.planner.adapt.replay_buffer == 'recent5'
    if condition == 'redBlock':
        assert cfg.env_kwargs_override.color == 'Red'
    else:
        assert cfg.env_kwargs_override is None
    if condition.startswith('snp'):
        assert cfg.ood_corruption == condition and cfg.corruption_seed == 20261126
        assert cfg.ood_level == (.01 if condition == 'snp1' else .05)
    else:
        assert cfg.ood_corruption is None
    assert cfg.eval_data_path == str(suite.target('L' if condition == 'L' else 'clean'))
    other = suite.command(row, condition, planner, not adaptive, tmp_path/'eval')
    strip = lambda xs: [s for s in xs if not s.startswith(('planner.adapt.steps=', 'planner.adapt.lr='))]
    assert strip(cmd) == strip(other)
    expected = suite.identity(row, condition, planner, adaptive)
    assert expected['training_seed'] == 1 and expected['evaluation_seed'] == 100
    assert expected['original_gate_passed'] is False
    assert json.loads((tmp_path/'selection.json').read_text()) == selection


@pytest.mark.parametrize('name', suite.CORE)
def test_seed1_changes_training_seed_without_changing_model_or_budget(tmp_path, monkeypatch, name):
    monkeypatch.setenv('DATASET_DIR', str(DATA.parent))
    original = next(r for r in json.loads((OUT/'manifest.json').read_text()) if r['id'] == name)
    row = copy.deepcopy(active_row(original, OUT))
    row.update(seed=1, output=str(tmp_path/name))
    cmd = train_command(row)
    with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'), version_base='1.1'):
        cfg = hydra.compose(config_name=cmd[3], overrides=cmd[4:])
    assert cfg.training.seed == 1 and cfg.training.epochs == 5
    assert list(cfg.training.checkpoint_epochs) == [3, 5]
    assert cfg.training.initial_checkpoint == original['initialization']
    assert cfg.model.forward_mode == original['forward']
    assert cfg.training.factorial_inverse_weight == original['inverse_weight']
    assert cfg.training.factorial_sigreg_weight == original['sigreg_weight']
    assert cfg.training.color_pair_mode == ('cross_window_random' if name.startswith('C') else 'default_only')


def test_seed1_never_reuses_seed0_even_with_same_model_name(tmp_path, monkeypatch):
    row = dict(id='C7', seed=1, output=str(tmp_path))
    (tmp_path/'selection.json').write_text(json.dumps(dict(selected_epoch=5, checkpoint_metrics={'5': {'sha256': 'newseed'}})))
    monkeypatch.setattr(suite, 'DEST', tmp_path/'suite')
    def forbidden(*args):
        raise AssertionError('Seed1 must not consult seed0 results')
    monkeypatch.setattr(suite, 'original_on', forbidden)
    monkeypatch.setattr(suite, 'noise_on', forbidden)
    assert suite.result(row, 'redBlock', 'cem', True)[0] is None
    assert suite.result(row, 'snp5', 'cem', True)[0] is None


def test_stale_attempt_is_not_reused(tmp_path, monkeypatch):
    row = dict(id='C7', seed=1, output=str(tmp_path))
    (tmp_path/'selection.json').write_text(json.dumps(dict(selected_epoch=5, checkpoint_metrics={'5': {'sha256': 'newseed'}})))
    monkeypatch.setattr(suite, 'DEST', tmp_path/'suite')
    path = suite.cell_path(row, 'default', 'gd', False)/'attempt_1'
    path.mkdir(parents=True)
    expected = suite.identity(row, 'default', 'gd', False)
    (path/'complete.json').write_text(json.dumps(dict(expected, checkpoint_sha256='oldcheckpoint')))
    (path/'per_iter_logs.json').write_text('\n'.join(json.dumps(dict(sample_idx=i, step=1, success=True)) for i in range(50)))
    assert suite.result(row, 'default', 'gd', False)[0] is None
    (path/'complete.json').write_text(json.dumps(expected))
    assert sum(suite.result(row, 'default', 'gd', False)[0].values()) == 50


def test_gate_rejected_d3_off_is_pending_not_selected_checkpoint_error(tmp_path, monkeypatch):
    row = dict(id='D3', seed=0, output=str(tmp_path))
    (tmp_path/'selection.json').write_text(json.dumps(dict(selected_epoch=None, checkpoint_metrics={'5': {'sha256': 'checkpoint'}})))
    monkeypatch.setattr(suite, 'DEST', tmp_path/'suite')
    assert suite.result(row, 'default', 'cem', False)[0] is None
    assert suite.result(row, 'redBlock', 'gd', False)[0] is None
