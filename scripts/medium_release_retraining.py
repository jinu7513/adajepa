"""Prepare and execute the four explicitly authorized Medium release-recipe fits.

Uses a private source snapshot. No existing job or checkpoint is modified.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/home/jinwoo/adajepa-point-maze')
PREP=ROOT/'preparation/original_medium_recipe_20261207'
RUNTIME=PREP/'runtime'
DATA=Path('/home/jinwoo/adajepa-experiments/data_full/point_maze_medium')
OUTPUT=ROOT/'outputs/release_recipe_v2_20261207'
QUEUE=Path('/home/jinwoo/adajepa-visual-robustness/long_training_20261202')
NAMES=('D0','D7','S7','C7')

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def save(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,indent=2)+'\n'); tmp.replace(path)

def snapshot():
    import shutil
    if (PREP/'pinned_files.json').exists(): raise RuntimeError('Prepared snapshot is frozen')
    RUNTIME.mkdir(exist_ok=True)
    for folder in ('models','datasets','metrics','scripts','distributed_fn','planning','env','conf'):
        for source in (ROOT/folder).rglob('*'):
            if source.is_file() and source.suffix in ('.py','.yaml','.yml'):
                target=RUNTIME/source.relative_to(ROOT); target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,target)
    for source in ROOT.glob('*.py'): shutil.copy2(source,RUNTIME/source.name)
    shutil.copy2(Path(__file__).with_name('medium_reproduction_support.py'),RUNTIME/'medium_reproduction_support.py')
    p=RUNTIME/'models/visual_world_model.py'; text=p.read_text()
    before='        z = self.encode(obs, act)\n        z_src ='
    assert text.count(before)==1
    text=text.replace(before,'        z = self.encode(obs, act)\n        self._observed_visual = self.visual_only(z)\n        z_src =')
    before='            z_target = self.encode(target_obs, act)'; assert text.count(before)==1
    text=text.replace(before,'            from medium_reproduction_support import target_batch_statistics\n            with target_batch_statistics(self.encoder):\n                z_target = self.encode(target_obs, act)')
    p.write_text(text)
    p=RUNTIME/'train.py'; text=p.read_text()
    before='self.model.encode_obs({"visual": obs["visual"], "proprio": obs["proprio"]})["visual"]'
    assert text.count(before)==1
    text=text.replace(before,'self.model._observed_visual')
    text=text.replace('return saved_epoch + epoch_budget + 1','return epoch_budget + 1')
    p.write_text(text)

def prepare():
    snapshot()
    import torch
    from omegaconf import OmegaConf
    torch.set_num_threads(2)
    release=PREP/'release/mediummaze_dynamics_shift'
    original=OmegaConf.load(release/'hydra.yaml')
    paired=PREP/'data'; paired.mkdir(exist_ok=True)
    for name in ('colors','states.pth','actions.pth','seq_lengths.pth'):
        path=paired/name
        if not path.exists(): path.symlink_to(DATA/name)
    states=torch.load(DATA/'states.pth',weights_only=False).float()
    actions=torch.load(DATA/'actions.pth',weights_only=False).float()
    lengths=torch.load(DATA/'seq_lengths.pth',weights_only=False)
    assert states.shape==(4000,100,4) and actions.shape==(4000,100,2)
    order=torch.randperm(len(states),generator=torch.Generator().manual_seed(42)).tolist()
    save(paired/'manifest.json',dict(train_episodes=order[:3600],val_episodes=order[3600:],
        split_seed=42,normalization='all source trajectories, matching native PointMazeDataset',
        dataset_source=str(DATA),release_split_ids_available=False))
    stats={}
    for prefix,values in [('state',states),('action',actions)]:
        flat=torch.cat([v[:int(n)] for v,n in zip(values,lengths)])
        stats[prefix+'_mean']=flat.mean(0); stats[prefix+'_std']=flat.std(0)
    torch.save(stats,paired/'normalization.pth')
    cfgs=PREP/'configs'; cfgs.mkdir(exist_ok=True)
    for name in NAMES:
        cfg=OmegaConf.create(OmegaConf.to_container(original,resolve=True))
        mode='default_only' if name.startswith('D') else ('same_window_random' if name=='S7' else 'cross_window_random')
        cfg.training.update(dict(research_track='factorial16',gradient_mode=None,encoder_eval_mode=False,
            initial_checkpoint=None,inverse_weight=0.,color_pair_mode=mode,
            factorial_inverse_weight=0. if name=='D0' else .1,factorial_inverse_hidden=128,
            factorial_inverse_lr=.0005,factorial_sigreg_weight=0. if name=='D0' else .01,
            factorial_sigreg_projections=128,checkpoint_epochs=[5,10,15,20],archive_every_epoch=False,
            save_every_x_iterations=2000,save_frozen_encoder=True))
        cfg.model.forward_mode='direct' if name=='D0' else 'residual'
        cfg.env.dataset=dict(_target_='medium_reproduction_support.load_release_medium',data_path=str(paired),
            normalize_action=True,n_rollout=None,color_domains=['default','blue','green'],
            color_pair_mode=mode,color_seed=0,validation_color_domain=None,
            transform=OmegaConf.to_container(original.env.dataset.transform,resolve=True))
        cfg.wandb_project='adajepa_medium_release_recipe_v2'; cfg.wandb_run_name=f'{name}-seed0'
        cfg.hydra=dict(run=dict(dir=str(OUTPUT/name)),job=dict(chdir=True))
        cfg.ckpt_base_path=str(OUTPUT)
        OmegaConf.save(cfg,cfgs/f'{name}.yaml')
    paths=[release/'hydra.yaml',release/'checkpoints/model_latest.pth',PREP/'released_medium.zip']
    provenance={str(p.relative_to(PREP)):dict(sha256=digest(p),bytes=p.stat().st_size) for p in paths}
    save(PREP/'release_provenance.json',dict(drive_file_id='1Z6gdqEcXrRb4NqHMV9AR0dZIUPL5grf2',files=provenance,
        scope='PointMaze Medium, four fresh seed0 fits,20 total epochs; not PushT',
        normalization='all4000 source trajectories, native-loader convention',split_seed=42))
    print('Prepared four configs and source-compatible normalization/split.')

def verify():
    manifest=json.loads((PREP/'pinned_files.json').read_text())
    for path,expected in manifest.items():
        if digest(path)!=expected: raise RuntimeError(f'Pinned input changed: {path}')

def run(name):
    if os.environ.get('ADAJEPA_QUEUE_OWNS_GPU')!='1': raise RuntimeError('Exclusive queue admission required')
    verify()
    out=OUTPUT/name
    if (out/'complete.json').exists(): raise RuntimeError('Already complete; refusing duplicate')
    out.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(2)
    # Each launch resumes to total epoch20, not twenty additional epochs.
    command=[sys.executable,'-u',str(RUNTIME/'train.py'),'--config-path',str(PREP/'configs'),'--config-name',name]
    env=dict(os.environ,PYTHONPATH=str(RUNTIME),WANDB_MODE='offline')
    started=time.time()
    # Only our child is bounded; unrelated GPU processes are never signalled.
    try:
        subprocess.run(command,cwd=RUNTIME,env=env,check=True,timeout=72*3600)
    except BaseException as exc:
        save(out/'attempt_failure.json',dict(state='incomplete',error=repr(exc),elapsed=time.time()-started))
        raise
    ckpt=out/'checkpoints/model_20.pth'
    payload=torch.load(ckpt,map_location='cpu',weights_only=False)
    assert payload['epoch']==20 and payload.get('optimizer_steps',0)>0
    for key in ('encoder','predictor','action_encoder','proprio_encoder','decoder'):
        assert payload[key] is not None
        assert all(torch.isfinite(t).all() for t in payload[key].state_dict().values())
    save(out/'complete.json',dict(state='complete',epoch=20,optimizer_steps=payload['optimizer_steps'],
        checkpoint=str(ckpt),sha256=digest(ckpt),elapsed_seconds=time.time()-started))

def register():
    verify()
    checks=json.loads((PREP/'validation.json').read_text())
    assert checks['state']=='passed'
    path=QUEUE/'medium_release_recipe_v2_jobs.json'
    if path.exists(): raise RuntimeError('Already registered; do not duplicate')
    jobs=[]
    for i,name in enumerate(NAMES):
        jobs.append(dict(id=f'medium_release_v2_{name}_seed0',family='medium_release',priority=13000+i,
            command=['bash',str(ROOT/'maze_python.sh'),str(PREP/'runner.py'),'run','--model',name],
            cwd=str(ROOT),completion=str(OUTPUT/name/'complete.json'),completion_kind='json_complete',
            depends=[],env=dict(ADAJEPA_QUEUE_OWNS_GPU='1'),
            authorization='User requested source-matched D0 and matched D7/S7/C7, December7; seed0,20epochs each'))
    save(path,jobs)
    print('Registered four exclusive jobs; existing jobs and priorities preserved.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','register','verify']);p.add_argument('--model',choices=NAMES)
    a=p.parse_args()
    if a.action=='run':
        if not a.model:p.error('--model required')
        run(a.model)
    else: globals()[a.action]()
