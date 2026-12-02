"""Deterministic Medium preparation. Raw physics is never advanced for renders."""
import argparse,json,hashlib,os,time,shutil
from pathlib import Path
import numpy as np
import torch
from env.pointmaze.point_maze_wrapper import PointMazeWrapper
from env.pointmaze.maze_model import MEDIUM_MAZE
SOURCE=Path(os.environ.get('ADAJEPA_MEDIUM_SOURCE',Path(os.environ.get('DATASET_DIR','data'))/'point_maze_medium_states'))
DEST=SOURCE.with_name('point_maze_medium')
def save(path,x):
    t=path.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(path)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def init():
    DEST.mkdir(exist_ok=True)
    s=torch.load(SOURCE/'states.pth',weights_only=False).float();a=torch.load(SOURCE/'actions.pth',weights_only=False).float()
    lengths=torch.load(SOURCE/'seq_lengths.pth',weights_only=False)
    assert s.shape==(4000,100,4) and a.shape==(4000,100,2) and (lengths==100).all()
    assert torch.isfinite(s).all() and torch.isfinite(a).all() and a.abs().max()<=1
    ids=np.random.default_rng(20261201).permutation(4000);train=ids[:3600].tolist();val=ids[3600:].tolist()
    meta=dict(source_hashes={n:digest(SOURCE/n) for n in ['states.pth','actions.pth','seq_lengths.pth','metadata.pth']},
        train_episodes=train,val_episodes=val,split_seed=20261201,train_colors=['default','blue','green'],test_color='redBlock',
        renderer='MuJoCo210 exact qpos/qvel with forward; no simulation step;224x224',
        image_format='lossless uint8 .npy memory maps',proprio='full x,y,vx,vy, identical across colors')
    if (DEST/'manifest.json').exists():assert json.loads((DEST/'manifest.json').read_text())==meta
    else:save(DEST/'manifest.json',meta)
    for n in ['states.pth','actions.pth','seq_lengths.pth']:
        if not (DEST/n).exists():shutil.copy2(SOURCE/n,DEST/n)
    torch.save(dict(action_mean=a[train].mean((0,1)),action_std=a[train].flatten(0,1).std(0),
                    state_mean=s[train].mean((0,1)),state_std=s[train].flatten(0,1).std(0)),DEST/'normalization.pth')
    return s.numpy(),a.numpy(),meta
def env():
    e=PointMazeWrapper(maze_spec=MEDIUM_MAZE,reset_target=False,reward_type='sparse');e.prepare_for_render();return e
def render(e,state,color):
    e.set_state(state[:2],state[2:]);e.set_marker();e.update_env({'color':color})
    return e._render_frame()
def audit(s,a):
    e=env();errors=[];wrong=[]
    for ep in np.random.default_rng(42).choice(len(s),20,False):
        for t in [0,20,50,98]:
            e.set_state(s[ep,t,:2],s[ep,t,2:]);e.step(a[ep,t]);errors.append(float(np.max(np.abs(e._get_obs()['proprio']-s[ep,t+1]))))
            e.set_state(s[ep,t,:2],s[ep,t,2:]);e.step(a[ep,(t+1)%100]);wrong.append(float(np.max(np.abs(e._get_obs()['proprio']-s[ep,t+1]))))
    assert max(errors)<1e-3,(max(errors),np.median(errors))
    default=render(e,s[0,0],'default');state=e._get_obs()['proprio'].copy();original_step=e.step
    e.step=lambda *args:(_ for _ in ()).throw(AssertionError('Rendering advanced physics'))
    colors={c:render(e,s[0,0],c) for c in ['default','blue','green','redBlock']}
    assert all(np.array_equal(e._get_obs()['proprio'],state) for c in colors)
    assert all(not np.array_equal(colors[x],colors[y]) for x in colors for y in colors if x!=y)
    assert np.array_equal(default,render(e,s[0,0],'default'))
    from PIL import Image
    Image.fromarray(np.concatenate(list(colors.values()),axis=1)).save(DEST/'appearance_preview.png')
    e.step=original_step;e.close()
    save(DEST/'physics_audit.json',dict(samples=len(errors),max_next_state_error=max(errors),median_error=float(np.median(errors)),
        wrong_action_median_error=float(np.median(wrong)),distinct_colors=True,no_physics_step_render=True))
def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1);args=p.parse_args()
    if args.smoke:
        s,a,meta=init();audit(s,a);ids=meta['train_episodes'][:2]+meta['val_episodes'][:2]
    else:
        meta=json.loads((DEST/'manifest.json').read_text());s=torch.load(DEST/'states.pth',weights_only=False).numpy();ids=list(range(4000))[args.worker::args.workers]
    e=env();val=set(meta['val_episodes']);start=time.time()
    for index,ep in enumerate(ids):
        colors=['default','blue','green']+(['redBlock'] if ep in val else [])
        for c in colors:
            directory=DEST/'colors'/c;directory.mkdir(parents=True,exist_ok=True);path=directory/f'episode_{ep:04d}.npy'
            if path.exists():
                x=np.load(path,mmap_mode='r');assert x.shape==(100,224,224,3) and x.dtype==np.uint8;continue
            tmp=path.with_suffix('.tmp.npy');x=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.uint8,shape=(100,224,224,3))
            for t,state in enumerate(s[ep]):x[t]=render(e,state,c)
            x.flush();del x;tmp.replace(path)
        save(DEST/f'render_worker_{args.worker}.json',dict(state='running',episodes_done=index+1,total=len(ids),last_episode=ep,elapsed_seconds=time.time()-start,smoke=args.smoke))
        if index%10==0:print('rendered',index+1,'/',len(ids),'elapsed',round(time.time()-start),flush=True)
    e.close();save(DEST/f'render_worker_{args.worker}.json',dict(state='complete',episodes_done=len(ids),smoke=args.smoke))
if __name__=='__main__':main()
