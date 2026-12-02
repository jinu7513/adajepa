import importlib.util,json
from pathlib import Path
from types import SimpleNamespace
import pytest
p=Path(__file__).resolve().parents[1]/'scripts/paper_b_s6.py';spec=importlib.util.spec_from_file_location('s6',p);s6=importlib.util.module_from_spec(spec);spec.loader.exec_module(s6)
def source():return next(r for r in json.loads((s6.OUT/'same_window_controls/manifest.json').read_text()) if r['id']=='S7')
def test_only_residual_and_identity_change():
 a=source();b=s6.row_from_s7(a);assert {k for k in a if a[k]!=b[k]}=={'id','forward','output'};assert b['forward']=='direct';assert b['inverse_weight']==.1 and b['sigreg_weight']==.01;assert a['output']!=b['output']
def test_immutable(tmp_path):
 p=tmp_path/'manifest.json';s6.immutable(p,{'seed':0});s6.immutable(p,{'seed':0})
 with pytest.raises(RuntimeError):s6.immutable(p,{'seed':1})
def test_color_schedule_matches_s7():
 from datasets.pusht_dset import ColorPairPushTDataset
 def ds():
  a=ColorPairPushTDataset.__new__(ColorPairPushTDataset);a.color_domains=('default','blue','green');a.color_pair_mode='same_window_random';a.color_seed=0;a.epoch_shared=SimpleNamespace(value=1);return a
 a,b=ds(),ds();x=[a.pair_for(0,i) for i in range(120)];assert x==[b.pair_for(0,i) for i in range(120)];assert all(i==j for i,j in x);assert len(set(x))==3;a.set_epoch(2);assert x!=[a.pair_for(0,i) for i in range(120)]
def test_training_and_eval_scope():
 b=s6.row_from_s7(source());c=s6.train_command(b);assert 'training.epochs=5' in c and 'model.forward_mode=direct' in c and 'training.color_pair_mode=same_window_random' in c
 text=p.read_text();assert "for color in ['default','redBlock']" in text;assert 'Partial evaluation retained' in text;assert '.shared-eval-gpu' in text

def test_fixed_epoch_gate_registration(tmp_path,monkeypatch):
 monkeypatch.setattr(s6,'ROOT',tmp_path);s6.prepare();a=json.loads((tmp_path/'execution_protocol.json').read_text());assert a['deployment_epoch']==5 and a['checkpoint_epochs']==[3,5]
