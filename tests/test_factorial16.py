import json
from pathlib import Path

import pytest
import torch
from torch import nn

from models.observed_delta_inverse import ObservedDeltaInverse
from models.sigreg import sigreg
from models.visual_world_model import VWorldModel
from models.vit import ViTPredictor
from planning.adajepa import AdaJEPATrainer
from scripts.factorial16 import ROOT, active_row, eval_command, manifest, train_command
from scripts.report_factorial16 import outcomes


def test_deployment_records_require_matching_artifact_and_contiguous_steps(tmp_path):
    marker = {'epoch': 3, 'checkpoint_sha256': 'checkpoint-A', 'episodes': 2}
    (tmp_path / 'complete.json').write_text(json.dumps(marker))
    records = [{'sample_idx': 0, 'step': 1, 'success': False},
               {'sample_idx': 0, 'step': 2, 'success': True},
               {'sample_idx': 1, 'step': 1, 'success': False}]
    log = tmp_path / 'per_iter_logs.json'
    log.write_text('\n'.join(map(json.dumps, records)))
    assert outcomes(tmp_path, expected=marker, episodes=2) == {0: True, 1: False}
    assert outcomes(tmp_path, expected=dict(marker, checkpoint_sha256='checkpoint-B'), episodes=2) is None
    records[1]['step'] = 3
    log.write_text('\n'.join(map(json.dumps, records)))
    assert outcomes(tmp_path, expected=marker, episodes=2) is None


@pytest.mark.parametrize('condition', ('default', 'redBlock'))
@pytest.mark.parametrize('planner', ('cem', 'gd'))
def test_deployment_command_composes_production_hydra_config(tmp_path, condition, planner):
    import hydra

    (tmp_path / 'selection.json').write_text(json.dumps({'selected_epoch': 3}))
    row = {'output': str(tmp_path), 'evaluation_episodes_per_color': 50, 'evaluation_seed': 100}
    if planner == 'gd':
        from scripts.factorial16_gd import gd_command
        command = gd_command(row, condition)
    else:
        command = eval_command(row, condition)
    with hydra.initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.1'):
        config = hydra.compose(config_name=command[3], overrides=command[4:])
    assert config.n_evals == 50
    assert config.planner.adapt.finetune_predictor is True
    assert config.planner.adapt.finetune_encoder is False
    assert config.planner.adapt.probe_feedback is True
    assert config.env_kwargs_override == ({'color': 'Red'} if condition == 'redBlock' else None)
    assert config.planner.max_iter == 20
    expected = {'gd': 'planning.gd.GDPlanner', 'cem': 'planning.cem.CEMPlanner'}
    assert config.planner.sub_planner.target == expected[planner]


def test_five_epoch_override_reaches_training_entrypoint(tmp_path):
    import hydra

    row = manifest(tmp_path)[0]
    (tmp_path / 'execution_protocol.json').write_text(json.dumps({
        'training_epochs': 5, 'checkpoint_epochs': [3, 5], 'deployment_epoch': 5,
    }))
    updated = active_row(row, tmp_path)
    command = train_command(updated)
    with hydra.initialize_config_dir(config_dir=str(ROOT / 'conf'), version_base='1.1'):
        config = hydra.compose(config_name='train', overrides=command[4:])
    assert config.training.epochs == 5
    assert list(config.training.checkpoint_epochs) == [3, 5]
    assert row['epochs'] == 10


def test_invalid_deployment_epoch_is_rejected(tmp_path):
    row = {'epochs': 10}
    (tmp_path / 'execution_protocol.json').write_text(json.dumps({
        'training_epochs': 5, 'checkpoint_epochs': [3, 5], 'deployment_epoch': 10,
    }))
    with pytest.raises(ValueError, match='Deployment epoch'):
        active_row(row, tmp_path)


@pytest.mark.parametrize('name', ('blur', 'snp1', 'snp5'))
def test_corruption_command_and_reproducible_feedback(tmp_path, name):
    import hydra
    import numpy as np
    from scripts.eval_c7_corruptions import LEVELS, corruption_command
    from planning.evaluator import PlanEvaluator

    (tmp_path/'selection.json').write_text(json.dumps({'selected_epoch':5}))
    row = {'output':str(tmp_path), 'evaluation_seed':100, 'evaluation_episodes_per_color':50}
    command = corruption_command(row, name, tmp_path/'eval')
    with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'), version_base='1.1'):
        cfg = hydra.compose(config_name=command[3], overrides=command[4:])
    assert cfg.ood_corruption == name
    assert cfg.ood_level == LEVELS[name]
    assert cfg.planner.adapt.finetune_encoder is False
    def evaluator():
        e = PlanEvaluator.__new__(PlanEvaluator)
        e.seed = [101]
        e.corruption_seed = 20261126
        e._corruption_calls = {}
        e.ood_corruption, e.ood_level = 'snp1', .01
        return e
    obs = {'visual':np.full((1,2,32,32,3),128,dtype=np.uint8), 'proprio':np.ones((1,2,4))}
    a, b = evaluator(), evaluator()
    first = a._corrupt(obs, random_per_call=True)
    repeated = b._corrupt(obs, random_per_call=True)
    following = a._corrupt(obs, random_per_call=True)
    assert np.array_equal(first['visual'], repeated['visual'])
    assert not np.array_equal(first['visual'], following['visual'])
    assert np.array_equal(first['proprio'], obs['proprio'])


class TinyEncoder(nn.Module):
    emb_dim = 8
    latent_ndim = 1
    name = 'tiny'

    def __init__(self):
        super().__init__()
        self.net = nn.Linear(3, 8)

    def forward(self, x):
        return self.net(x.mean((-2, -1)))[:, None]


class TinyEmbedding(nn.Module):
    emb_dim = 4

    def __init__(self, channels):
        super().__init__()
        self.net = nn.Linear(channels, 4)

    def forward(self, x):
        return self.net(x)


def make_world(mode):
    return VWorldModel(
        image_size=16, num_hist=3, num_pred=1,
        encoder=TinyEncoder(), proprio_encoder=TinyEmbedding(4),
        action_encoder=TinyEmbedding(10), decoder=None,
        predictor=ViTPredictor(num_patches=1, num_frames=3, dim=16,
                               depth=2, heads=2, dim_head=8, mlp_dim=32),
        proprio_dim=4, action_dim=4, concat_dim=1,
        num_action_repeat=1, num_proprio_repeat=1,
        train_encoder=True, train_predictor=True,
        train_decoder=False, stop_grad=True, forward_mode=mode)


@pytest.mark.parametrize('mode', ('direct', 'residual'))
@pytest.mark.parametrize('inverse', (False, True))
@pytest.mark.parametrize('use_sigreg', (False, True))
@pytest.mark.parametrize('appearance', ('default_only', 'cross_window'))
def test_one_batch_all_cells(mode, inverse, use_sigreg, appearance):
    torch.manual_seed(10)
    model = make_world(mode)
    obs = {'visual': torch.randn(4, 4, 3, 16, 16),
           'proprio': torch.randn(4, 4, 4)}
    if appearance == 'cross_window':
        obs['visual_target'] = obs['visual'] + 0.1
    else:
        obs['visual_target'] = obs['visual'].clone()
    act = torch.randn(4, 4, 10)
    pred, _, _, fwd, _ = model(obs, act)
    assert pred.shape == (4, 3, 1, 16)
    loss = fwd
    inverse_head = ObservedDeltaInverse(8, 10, 16) if inverse else None
    if inverse:
        real = model.encode_obs(obs)['visual']
        loss = loss + 0.1 * inverse_head(real, act)
    if use_sigreg:
        real = model.encode_obs(obs)['visual']
        loss = loss + 0.01 * sigreg(real, projections=8)
    assert loss.isfinite()
    loss.backward()
    assert model.encoder.net.weight.grad is not None
    assert model.encoder.net.weight.grad.isfinite().all()
    assert model.predictor.transformer.layers[-1][0].to_qkv.weight.grad is not None
    if inverse:
        assert inverse_head.net[0].weight.grad is not None
    state = model.state_dict()
    loaded = make_world(mode)
    loaded.load_state_dict(state)
    assert loaded.forward_mode == mode


def test_residual_skip_and_online_parameter_whitelist():
    torch.manual_seed(3)
    model = make_world('residual')
    src = torch.randn(2, 3, 1, 16)
    raw = model.predictor(src.reshape(2, 3, 16)).reshape_as(src)
    pred = model.predict(src)
    assert torch.allclose(pred[..., :12], raw[..., :12] + src[..., :12])
    assert torch.allclose(pred[..., 12:], raw[..., 12:])
    trainer = AdaJEPATrainer(model, lr=1e-3, finetune_encoder=False,
                             finetune_predictor=True, last_layer_only=True)
    expected = {id(p) for p in model.predictor.transformer.layers[-1].parameters()}
    expected |= {id(p) for p in model.predictor.transformer.norm.parameters()}
    assert {id(p) for p in trainer._ada_predictor_params} == expected
    assert not any(id(p) in expected for p in model.encoder.parameters())
    obs = {'visual': torch.randn(2, 4, 3, 16, 16),
           'proprio': torch.randn(2, 4, 4)}
    action = torch.randn(2, 3, 10)
    losses = trainer.finetune([obs], [action])
    assert len(losses) == 1 and losses[0] >= 0
    assert all(p.grad is None for p in model.encoder.parameters())
    assert all(p.grad is not None for p in trainer._ada_predictor_params)
    trainer.reset()


def test_sigreg_noncollapse_and_gradient():
    torch.manual_seed(4)
    gaussian = torch.randn(512, 1, 1, 8, requires_grad=True)
    collapsed = torch.zeros(512, 1, 1, 8)
    good = sigreg(gaussian, projections=256)
    bad = sigreg(collapsed, projections=256)
    assert good < bad
    good.backward()
    assert gaussian.grad is not None and gaussian.grad.abs().sum() > 0


def test_manifest_complete(tmp_path):
    rows = manifest(tmp_path)
    assert len(rows) == 16
    assert {r['id'] for r in rows} == {f'{p}{i}' for p in ('D', 'C') for i in range(8)}
    assert all(r['initialization_sha256'] == rows[0]['initialization_sha256'] for r in rows)
    assert 'redBlock' not in rows[0]['colors']
    assert json.loads((tmp_path / 'manifest.json').read_text()) == rows
