"""Post-hoc frozen-encoder linear RGB reconstruction; never a native JEPA decoder."""
import json
from pathlib import Path
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datasets.pusht_dset import FixedColorPushTDataset
from scripts.probe_factorial16 import sample_states
from scripts.factorial16 import OUT, sha256
from scripts.adaptation_gain import save
from plan import load_model

DEST=OUT/'C7'/'reconstruction_probe'
COLORS=('default','blue','green','redBlock')


class Frames(Dataset):
    def __init__(self,root,split,pairs,colors,transform):
        self.pairs=pairs;self.colors=colors
        self.datasets={c:FixedColorPushTDataset(data_path=str(root/split),color_domain=c,transform=transform) for c in set(colors)}
    def __len__(self):return len(self.pairs)
    def __getitem__(self,i):
        episode,frame=self.pairs[i]
        obs,_,_,_=self.datasets[self.colors[i]].get_frames(episode,range(frame,frame+1))
        return obs['visual'][0]


@torch.no_grad()
def extract(model,dataset):
    features=[];pixels=[]
    for index,images in enumerate(DataLoader(dataset,batch_size=32,num_workers=2)):
        encoded=model.encoder(model.encoder_transform(images.cuda())).mean(1)
        # Production image normalization is mean=.5/std=.5; invert it explicitly.
        rgb=F.interpolate(images*.5+.5,size=(56,56),mode='area').clamp(0,1)
        features.append(encoded.float().cpu());pixels.append(rgb.flatten(1))
        if index%8==0:print(f'encoded {min((index+1)*32,len(dataset))}/{len(dataset)}',flush=True)
    return torch.cat(features),torch.cat(pixels)


def main():
    DEST.mkdir(parents=True,exist_ok=True);run=OUT/'C7'
    cfg=OmegaConf.load(run/'hydra.yaml');selection=json.loads((run/'selection.json').read_text())
    epoch=selection['selected_epoch'];checkpoint=run/'checkpoints'/f'model_{epoch}.pth'
    digest=sha256(checkpoint)
    assert digest==selection['checkpoint_metrics'][str(epoch)]['sha256']
    model=load_model(checkpoint,cfg,int(cfg.num_action_repeat),torch.device('cuda'));model.eval()
    assert model.decoder is None, 'This diagnostic is for a decoder-free checkpoint'
    transform=hydra.utils.instantiate(cfg.env.dataset.transform)
    # Assert the normalization assumed by the reconstruction targets.
    norms=[t for t in transform.transforms if hasattr(t,'mean') and hasattr(t,'std')]
    assert len(norms)==1 and list(norms[0].mean)==[.5]*3 and list(norms[0].std)==[.5]*3
    root=Path(cfg.env.dataset.data_path)
    base=FixedColorPushTDataset(data_path=str(root/'train'),color_domain='default',transform=transform)
    physical=sample_states(base,512,20261130);del base
    pairs=[p for p in physical for _ in range(3)];colors=list(COLORS[:3])*len(physical)
    train=Frames(root,'train',pairs,colors,transform)
    x,y=extract(model,train);del train
    mean=x.mean(0);scale=x.std(0).clamp_min(1e-4);x=(x-mean)/scale;bias=y.mean(0)
    # A fixed diagnostic capacity and lambda, no tuning on red/validation.
    weights=torch.linalg.solve(x.T@x+10*torch.eye(x.shape[1]),x.T@(y-bias))
    torch.save(dict(weights=weights,feature_mean=mean,feature_scale=scale,target_mean=bias,
                    checkpoint_sha256=digest,resolution=56,ridge_lambda=10),DEST/'linear_decoder.pth')
    base=FixedColorPushTDataset(data_path=str(root/'val'),color_domain='default',transform=transform)
    val_pairs=sample_states(base,64,20261130);del base
    all_pairs=[p for p in val_pairs for _ in COLORS];all_colors=list(COLORS)*len(val_pairs)
    val=Frames(root,'val',all_pairs,all_colors,transform)
    xv,yv=extract(model,val)
    raw=((xv-mean)/scale)@weights+bias;pred=raw.clamp(0,1)
    metrics={}
    for i,color in enumerate(COLORS):
        metrics[color]=dict(n=64,rgb_mse=float((pred[i::4]-yv[i::4]).square().mean()),
                            unclipped_rgb_mse=float((raw[i::4]-yv[i::4]).square().mean()))
    fig,axes=plt.subplots(6,4,figsize=(12,17))
    for scene in range(3):
        for c,color in enumerate(COLORS):
            idx=4*scene+c
            for row,flat,label in [(2*scene,yv[idx],'Original'),(2*scene+1,pred[idx],'Linear reconstruction')]:
                axes[row,c].imshow(flat.reshape(3,56,56).permute(1,2,0).numpy(),interpolation='nearest')
                axes[row,c].set_title(f'{label}: {color}\nval episode/frame {val_pairs[scene]}',fontsize=9)
                axes[row,c].axis('off')
    fig.suptitle('C7 frozen encoder — post-hoc linear RGB decoder (56 x 56)\nFit: train trajectories, default/blue/green only. Red held out. No online adaptation.',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.96));fig.savefig(DEST/'color_reconstruction.png',dpi=150);plt.close(fig)
    save(DEST/'results.json',dict(checkpoint_sha256=digest,train_physical_states=512,train_frames=1536,
                               train_colors=list(COLORS[:3]),validation_states=64,validation_pairs=val_pairs,
                               training_pairs=physical,metrics=metrics,
                               protocol='Frozen C7 encoder, mean token pooling, standardized features, ridge lambda10, 56x56 RGB. Red/val never fit. Three first seeded validation scenes shown without selecting by reconstruction quality.',
                               limitations='Post-hoc information readout, not native JEPA reconstruction or attention. Blur/failure may reflect limited linear decoder capacity. White background dominates RGB MSE. No proof of contour reliance.'))
    print(json.dumps(metrics),flush=True)


if __name__=='__main__':main()
