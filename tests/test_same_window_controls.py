import json
from types import SimpleNamespace
import hydra
import pytest
from datasets.pusht_dset import ColorPairPushTDataset
from scripts.factorial16 import OUT, ROOT, DATA, train_command
from scripts.same_window_controls import make_rows
from train import Trainer


def test_random_window_keeps_input_and_target_color_identical_and_changes_epoch():
    ds=ColorPairPushTDataset.__new__(ColorPairPushTDataset)
    ds.color_domains=('default','blue','green');ds.color_pair_mode='same_window_random';ds.color_seed=0
    ds.epoch_shared=SimpleNamespace(value=1)
    first=[ds.pair_for(0,i) for i in range(120)]
    assert all(a==b for a,b in first)
    assert {a for a,b in first}==set(ds.color_domains)
    assert first==[ds.pair_for(0,i) for i in range(120)]
    ds.set_epoch(2)
    second=[ds.pair_for(0,i) for i in range(120)]
    assert first!=second and all(a==b for a,b in second)


@pytest.mark.parametrize('n',[0,7])
def test_same_window_control_matches_original_except_pairing_and_budget(tmp_path,monkeypatch,n):
    monkeypatch.setenv('DATASET_DIR',str(DATA.parent))
    original=json.loads((OUT/'manifest.json').read_text())
    row=next(r for r in make_rows(original,tmp_path) if r['id']==f'S{n}')
    source=next(r for r in original if r['id']==f'C{n}')
    for key in ['initialization_sha256','split_sha256','evaluation_targets_sha256','seed','inverse_weight','sigreg_weight','forward','encoder_lr','predictor_lr','batch_size']:
        assert row[key]==source[key]
    cmd=train_command(row)
    with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'),version_base='1.1'):
        cfg=hydra.compose(config_name=cmd[3],overrides=cmd[4:])
    Trainer._validate_gradient_ablation(cfg)
    assert cfg.env.dataset.color_pair_mode=='same_window_random'
    assert cfg.training.epochs==5 and list(cfg.training.checkpoint_epochs)==[3,5]
    assert list(cfg.env.dataset.color_domains)==['default','blue','green']
    assert cfg.model.forward_mode==('residual' if n==7 else 'direct')
    assert cfg.training.factorial_inverse_weight==(.1 if n==7 else 0)
    assert cfg.training.factorial_sigreg_weight==(.01 if n==7 else 0)
    assert cfg.model.train_encoder and cfg.model.train_predictor
    assert not cfg.model.train_decoder
