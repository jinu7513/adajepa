"""CPU-only scientific-contract checks for the Medium release-recipe cohort."""
import copy
import importlib.util
import json
import sys
from pathlib import Path
import torch
from omegaconf import OmegaConf
import hydra

PREP=Path('/home/jinwoo/adajepa-point-maze/preparation/original_medium_recipe_20261207')
sys.path.insert(0,str(PREP/'runtime'))
from medium_reproduction_support import ReleaseMediumDataset, target_batch_statistics
from datasets.point_maze_dset import PointMazeDataset
from train import Trainer

def validate():
    torch.set_num_threads(2)
    checks={}
    cfgs={n:OmegaConf.load(PREP/'configs'/f'{n}.yaml') for n in ('D0','D7','S7','C7')}
    release=OmegaConf.load(PREP/'release/mediummaze_dynamics_shift/hydra.yaml')
    for cfg in cfgs.values():
        Trainer._validate_gradient_ablation(cfg)
        for key in ('seed','epochs','batch_size','straighten','encoder_lr','predictor_lr','decoder_lr','action_encoder_lr','stop_grad','mixed_precision'):
            assert cfg.training[key]==release.training[key],key
        for key in ('encoder','predictor','decoder','action_encoder','proprio_encoder'):
            assert cfg[key]==release[key],key
        assert cfg.has_decoder and cfg.model.train_decoder and not cfg.training.encoder_eval_mode
        assert cfg.training.initial_checkpoint is None and cfg.training.epochs==20
        assert cfg.env.num_workers==16
    checks['released_architecture_and_hyperparameters']='passed'
    assert Trainer._last_epoch_exclusive(5,20,None)==21
    checks['resume_total_epoch_budget']='passed'
    transform=hydra.utils.instantiate(release.env.dataset.transform)
    native=PointMazeDataset(data_path=str(PREP/'data'),normalize_action=True,transform=transform)
    paired=ReleaseMediumDataset(PREP/'data','train',transform,('default','blue','green'),'default_only',0)
    ids=torch.randperm(4000,generator=torch.Generator().manual_seed(42)).tolist()
    assert paired.source_ids==ids[:3600]
    meta=json.loads((PREP/'data/manifest.json').read_text())
    assert meta['val_episodes']==ids[3600:] and not set(meta['val_episodes']) & set(paired.source_ids)
    for key in ('action_mean','action_std','state_mean','state_std'):
        torch.testing.assert_close(getattr(native,key),getattr(paired,key),rtol=0,atol=0)
    obs,actions,states,_=paired.get_frames(0,[0,5,10,15])
    torch.testing.assert_close(actions,native.actions[ids[0],[0,5,10,15]],rtol=0,atol=0)
    torch.testing.assert_close(obs['proprio'],native.proprios[ids[0],[0,5,10,15]],rtol=0,atol=0)
    assert 'visual_target' not in obs
    checks['native_normalization_split_and_physical_inputs']='passed'
    for name,cfg in cfgs.items():
        ds=ReleaseMediumDataset(PREP/'data','train',transform,tuple(cfg.env.dataset.color_domains),cfg.training.color_pair_mode,0)
        sample=ds.get_frames(0,[0,5,10,15])[0]
        assert ('visual_target' in sample)==(name=='C7')
        for i in range(100):
            assert set(ds.pair_for(i,0)) <= {'default','blue','green'}
        for color in ('default','blue','green'):
            assert len(list((PREP/'data/colors'/color).glob('episode_*.npy')))==4000
    checks['color_controls_and_complete_training_cache']='passed'
    # Target BN must use batch statistics, preserve running buffers and support backward.
    bn=torch.nn.BatchNorm2d(3).train(); x=torch.randn(4,3,8,8,requires_grad=True)
    ref=copy.deepcopy(bn); y=ref(x); old=copy.deepcopy(bn.state_dict())
    with target_batch_statistics(bn): y2=bn(x)
    torch.testing.assert_close(y,y2,rtol=0,atol=0); y2.square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for key,value in old.items(): torch.testing.assert_close(value,bn.state_dict()[key],rtol=0,atol=0)
    checks['target_batch_statistics_and_gradients']='passed'
    original=torch.load(PREP/'release/mediummaze_dynamics_shift/checkpoints/model_latest.pth',map_location='cpu',weights_only=False)
    smoke=json.loads((PREP/'smoke_results.json').read_text()); assert smoke=={n:0 for n in cfgs}
    bns={}
    for name in cfgs:
        ck=torch.load(PREP/'smoke'/name/'checkpoints/model_1.pth',map_location='cpu',weights_only=False)
        assert ck['epoch']==1 and ck['optimizer_steps']==1
        for key in ('encoder','predictor','decoder','action_encoder','proprio_encoder'):
            assert {k:tuple(v.shape) for k,v in ck[key].state_dict().items()}=={k:tuple(v.shape) for k,v in original[key].state_dict().items()}
            assert all(torch.isfinite(v).all() for v in ck[key].state_dict().values())
        bns[name]=[int(v) for k,v in ck['encoder'].state_dict().items() if k.endswith('num_batches_tracked')]
        assert ck['encoder_optimizer']['param_groups'][0]['lr']==.0005
    assert all(v==bns['D0'] for v in bns.values()),bns
    # Numerical D0 parity with the untouched native forward on identical tensors.
    from models.visual_world_model import VWorldModel
    spec=importlib.util.spec_from_file_location('native_world_model','/home/jinwoo/adajepa-point-maze/models/visual_world_model.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    ck=torch.load(PREP/'smoke/D0/checkpoints/model_1.pth',map_location='cpu',weights_only=False)
    args={k:ck[k] for k in ('encoder','predictor','decoder','action_encoder','proprio_encoder')}
    m=VWorldModel(image_size=224,num_hist=3,num_pred=1,proprio_dim=10,action_dim=10,
        concat_dim=1,num_action_repeat=1,num_proprio_repeat=1,train_encoder=True,
        train_predictor=True,train_decoder=True,straighten='cos1e-1',**args).train()
    reference=copy.deepcopy(m);reference.__class__=module.VWorldModel
    sample_obs={k:v.unsqueeze(0) for k,v in obs.items()}
    # Dataset frames above are subsampled; the predictor receives five actions per token.
    sample_act=torch.zeros(1,4,10)
    torch.manual_seed(129); result=m(sample_obs,sample_act)
    torch.manual_seed(129); expected=reference(sample_obs,sample_act)
    for actual,truth in zip(result,expected):
        if isinstance(actual,torch.Tensor):torch.testing.assert_close(actual,truth,rtol=0,atol=0)
        elif isinstance(actual,dict):
            for key in actual:torch.testing.assert_close(actual[key],truth[key],rtol=0,atol=0)
    checks['D0_forward_exact_native_parity']='passed'
    checks['four_actual_training_validation_checkpoint_smokes']='passed'
    checks['same_batchnorm_update_counts']=bns
    result=dict(state='passed',device='CPU',checks=checks,
        limitations=['Batch2 smoke does not validate GPU batch32 memory or throughput.',
                     'Native normalization/physical input parity does not verify unavailable original rendered images.',
                     'Exact released split IDs are unavailable; use native loader split seed42.'])
    (PREP/'validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':validate()
