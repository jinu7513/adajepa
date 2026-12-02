import json
import hydra
import numpy as np
import pytest
from scripts.eval_c7_lshape import command, DEST
from scripts.factorial16 import ROOT, TARGETS


@pytest.mark.parametrize('shape',['T','L'])
@pytest.mark.parametrize('adaptive',[False,True])
def test_shape_command_preserves_budget(tmp_path,shape,adaptive):
    (tmp_path/'selection.json').write_text(json.dumps({'selected_epoch':5}))
    row=dict(output=str(tmp_path),evaluation_seed=100,evaluation_episodes_per_color=50)
    cmd=command(row,shape,adaptive,tmp_path/'out')
    with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'),version_base='1.1'):
        cfg=hydra.compose(config_name=cmd[3],overrides=cmd[4:])
    assert cfg.n_evals==50 and cfg.seed==100
    assert cfg.eval_data_path==str(TARGETS if shape=='T' else DEST/'L_segments.pkl')
    assert cfg.planner.adapt.steps==int(adaptive)
    assert cfg.planner.adapt.finetune_encoder is False
    assert cfg.planner.max_iter==20 and cfg.planner.sub_planner.horizon==25


def test_l_changes_real_geometry_and_goal_render():
    from env.pusht.pusht_wrapper import PushTWrapper
    e=PushTWrapper(with_velocity=True)
    state=np.array([100,100,250,260,0.3,0,0],dtype=np.float32)
    obs_t,st=e.prepare(1,state)
    vt=sorted([tuple(tuple(v) for v in s.get_vertices()) for s in e.block.shapes])
    e.update_env({'shape':'L'})
    obs_l,sl=e.prepare(1,state)
    vl=sorted([tuple(tuple(v) for v in s.get_vertices()) for s in e.block.shapes])
    assert vt!=vl
    assert not np.array_equal(obs_t['visual'],obs_l['visual'])
    assert e.eval_state(sl,sl)['success']
    shifted=sl.copy();shifted[4]+=np.pi/2
    assert not e.eval_state(sl,shifted)['success']
    e.close()
