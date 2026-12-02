"""Versioned exact-pose render cache. Does not step physics during rendering."""
import argparse,json,time
from pathlib import Path
import hydra,numpy as np,torch
from omegaconf import OmegaConf
from plan import load_model
from scripts.factorial16 import OUT,sha256
from scripts.adaptation_gain import save
from scripts.diagnose_c7_contact import ContactEnv,phases
from scripts.probe_transition_subspaces import REPLAYS,analyse
import scripts.probe_transition_subspaces as original
from datasets.pusht_dset import ACTION_MEAN,ACTION_STD,PROPRIO_MEAN,PROPRIO_STD


def render_exact_pose(env,state):
    # This is an image of a saved pose, NOT a simulator restoration for branching.
    # Setting angle first preserves requested body position despite offset CoM.
    env.block.angle=float(state[4]);env.block.position=tuple(map(float,state[2:4]))
    env.agent.position=tuple(map(float,state[:2]))
    env.space.reindex_shapes_for_body(env.block)
    env.space.reindex_shapes_for_body(env.agent)
    assert np.allclose(tuple(env.block.position),state[2:4],atol=1e-8,rtol=0)
    assert np.allclose(tuple(env.agent.position),state[:2],atol=1e-8,rtol=0)
    return env._render_frame('rgb_array').copy()

@torch.no_grad()
def encode_trace(model,transform,trace,color,device):
    env=ContactEnv(with_velocity=True);env.update_env({'color':{'default':'#778899','redBlock':'Red'}[color]})
    env.pair_contacts=0;env.pair_impulse=0.;sampled=trace['states'][::5];env.prepare(1,sampled[0])
    rgb=np.stack([render_exact_pose(env,s) for s in sampled]);env.close()
    images=transform(torch.as_tensor(rgb).permute(0,3,1,2).float()/255)
    state=torch.as_tensor(sampled,dtype=torch.float32)
    proprio=(torch.cat((state[:,:2],state[:,5:7]),-1)-PROPRIO_MEAN)/PROPRIO_STD
    obs={'visual':images.unsqueeze(0),'proprio':proprio.unsqueeze(0)}
    actions=(torch.as_tensor(trace['actions'],dtype=torch.float32)-ACTION_MEAN)/ACTION_STD
    actions=actions.reshape(-1,10).unsqueeze(0)
    padded=torch.cat((actions,torch.zeros_like(actions[:,:1])),1)
    z=model.encode({k:v.to(device) for k,v in obs.items()},padded.to(device)).detach()
    contact=trace['contact'].reshape(-1,5).any(1)
    return dict(obs=obs,actions=actions,z=z,features=model.visual_only(z)[0].mean(1).cpu(),state=state,contact=contact,phase=phases(contact),trace=trace,color=color)

def main():
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);a=p.parse_args();a.dest.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    # Override only within this dedicated process. Existing v2 workers keep old
    # caches/protocol; no file/global state in another process is modified.
    original.encode_trace=encode_trace
    results={};started=time.time()
    protocol=dict(version='exact-pose-probe-v4',fit='train/default only',models=['C4','C5','C6','C7','D6','D7'],render='direct pose assignment; no physics step; not full physics-state restoration',readout='ridge lambda1 common RMS',replay_sha256={p.name:sha256(p) for p in sorted(REPLAYS.glob('*.npz'))},source_sha256=sha256(Path(__file__)))
    save(a.dest/'protocol.json',protocol)
    for name in protocol['models']:
        d=a.dest/name;d.mkdir(exist_ok=True);t=time.time()
        save(a.dest/'status.json',dict(state='running',model=name,completed=list(results),updated_unix=t))
        cfg=OmegaConf.load(OUT/name/'hydra.yaml');cp=OUT/name/'checkpoints/model_5.pth';expected=json.loads((OUT/name/'selection.json').read_text())['checkpoint_metrics']['5']['sha256'];assert sha256(cp)==expected
        model=load_model(cp,cfg,int(cfg.num_action_repeat),torch.device('cpu'));model.eval();transform=hydra.utils.instantiate(cfg.env.dataset.transform)
        train=original.extract(model,transform,sorted(REPLAYS.glob('train_*.npz')),'default','cpu')
        val={c:original.extract(model,transform,sorted(REPLAYS.glob('val_*.npz')),c,'cpu') for c in ['default','redBlock']}
        for k in ['physical_delta','episode','transition','actions']:assert np.array_equal(val['default'][k],val['redBlock'][k])
        np.savez_compressed(d/'features.npz',**{'train_'+k:v for k,v in train.items()},**{c+'_'+k:v for c,data in val.items() for k,v in data.items()})
        analysis,bases=analyse(train,val);np.savez_compressed(d/'pca.npz',**bases)
        result=dict(id=name,checkpoint_sha256=expected,protocol=protocol,analysis=analysis,elapsed_seconds=time.time()-t);save(d/'results.json',result);save(d/'features_identity.json',dict(checkpoint_sha256=expected,replay_sha256=protocol['replay_sha256'],renderer=protocol['version']))
        results[name]=result;save(a.dest/'results.json',dict(models=results));del model
        print('DONE',name,'seconds',time.time()-t,flush=True)
    save(a.dest/'status.json',dict(state='complete',completed=list(results),elapsed_seconds=time.time()-started,updated_unix=time.time()))
if __name__=='__main__':
    try:main()
    except Exception as e:
        import sys
        d=Path(sys.argv[sys.argv.index('--dest')+1]);save(d/'status.json',dict(state='failed',error=repr(e)));raise
