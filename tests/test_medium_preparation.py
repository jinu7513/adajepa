import json
import numpy as np
import torch
import hydra
import pytest
from omegaconf import OmegaConf
from datasets.medium_color import load_medium_color
from scripts.prepare_medium import DEST,env,render
from scripts.medium_training import ROOT,command
from plan import load_model

def dataset(mode):
    return load_medium_color(None,str(DEST),color_pair_mode=mode,n_rollout=2,smoke_windows=2)

def test_disjoint_split_and_train_only_normalization():
    m=json.loads((DEST/'manifest.json').read_text());tr=m['train_episodes'];va=m['val_episodes']
    assert not set(tr)&set(va) and len(tr)==3600 and len(va)==400
    s=torch.load(DEST/'normalization.pth',weights_only=False)
    a=torch.load(DEST/'actions.pth',weights_only=False).float()
    assert torch.equal(s['action_mean'],a[tr].mean((0,1)))
    assert torch.equal(s['action_std'],a[tr].flatten(0,1).std(0))

def test_actual_color_pairs_share_actions_and_states():
    _,d=dataset('default_only');_,c=dataset('cross_window_random')
    for split in ['train','valid']:
        default=d[split];cross=c[split];cross.set_epoch(1)
        assert default.source_ids==cross.source_ids
        od,ad,sd,_=default.get_frames(0,range(20));oc,ac,sc,_=cross.get_frames(0,range(20))
        assert torch.equal(ad,ac) and torch.equal(sd,sc) and torch.equal(od['proprio'],oc['proprio'])
        assert torch.equal(od['visual'],od['visual_target'])
        assert not torch.equal(oc['visual'],oc['visual_target'])
        pairs=[cross.pair_for(0,i) for i in range(80)]
        assert all(a!=b and 'redBlock' not in (a,b) for a,b in pairs)
        assert len(set(pairs))==6
        cross.set_epoch(2);assert pairs!=[cross.pair_for(0,i) for i in range(80)]

def test_live_renderer_matches_cached_images_and_color_constructor():
    m=json.loads((DEST/'manifest.json').read_text());ep=m['val_episodes'][0]
    states=torch.load(DEST/'states.pth',weights_only=False).numpy();e=env()
    try:
        for c in ['default','blue','green','redBlock']:
            im=render(e,states[ep,0],c)
            assert np.array_equal(im,np.load(DEST/'colors'/c/f'episode_{ep:04d}.npy',mmap_mode='r')[0])
        from env.pointmaze.point_maze_wrapper import PointMazeWrapper
        from env.pointmaze.maze_model import MEDIUM_MAZE
        red=PointMazeWrapper(maze_spec=MEDIUM_MAZE,color='Red');red.prepare_for_render()
        assert np.allclose(red.model.site_rgba[red.model.site_name2id('particle_site')],[.9,.1,.1,1]);red.close()
    finally:e.close()

@pytest.mark.parametrize('name',['D0','D7','C0','C7'])
def test_full_training_configuration_and_saved_smoke_model(name):
    cmd=command(name,20)
    with hydra.initialize_config_dir(config_dir=str(ROOT/'conf'),version_base='1.1'):
        cfg=hydra.compose(config_name=cmd[4],overrides=cmd[5:])
    assert cfg.training.epochs==20 and list(cfg.training.checkpoint_epochs)==[5,10,15,20]
    assert cfg.env.dataset.n_rollout is None and 'smoke_windows' not in cfg.env.dataset
    assert cfg.training.initial_checkpoint is None and cfg.training.seed==0
    assert cfg.model.forward_mode==('residual' if name.endswith('7') else 'direct')
    run=ROOT/'preparation/smoke'/name;stored=OmegaConf.load(run/'hydra.yaml')
    cp=run/'checkpoints/model_1.pth';blob=torch.load(cp,map_location='cpu',weights_only=False)
    assert blob['epoch']==1 and blob['optimizer_steps']==1
    assert ('factorial_inverse_head' in blob)==name.endswith('7')
    model=load_model(cp,stored,int(stored.num_action_repeat),torch.device('cpu')).eval()
    d,_=dataset(str(stored.training.color_pair_mode));o,a,_=d['valid'][0]
    with torch.no_grad():
        z=model.encode({k:v[None] for k,v in o.items()},a[None]);pred=model.predict(z[:,:3])
    assert torch.isfinite(pred).all() and pred.shape==z[:,:3].shape

@pytest.mark.parametrize('planner',['cem','gd'])
def test_planner_smoke_executed_feedback_and_adaptation(planner):
    path=ROOT/'preparation/planning_smoke'/planner
    rows=[json.loads(x) for x in (path/'per_iter_logs.json').read_text().splitlines()]
    assert len(rows)==2 and {r['sample_idx'] for r in rows}=={0}
    assert [r['step'] for r in rows]==[1,2]
    log=(ROOT/'preparation'/f'planning_{planner}.log').read_text()
    assert 'AdaJEPA step 1/1' in log and 'total_planning_main_s=' in log
