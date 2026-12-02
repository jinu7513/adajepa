"""Disjoint episode splits and exact paired Medium renders, train-only scaling."""
import json,multiprocessing
from pathlib import Path
import numpy as np
import torch
from datasets.traj_dset import TrajDataset,TrajSlicerDataset
from datasets.pusht_dset import ColorPairPushTDataset

class MediumColorDataset(TrajDataset):
    pair_for=ColorPairPushTDataset.pair_for
    set_epoch=ColorPairPushTDataset.set_epoch
    def __init__(self,path,split,transform,color_domains,color_pair_mode,color_seed,normalize_action=True,n_rollout=None):
        self.data_path=Path(path);self.transform=transform
        self.color_domains=tuple(color_domains);self.color_pair_mode=color_pair_mode;self.color_seed=int(color_seed)
        self.epoch_shared=multiprocessing.Value('i',0)
        meta=json.loads((self.data_path/'manifest.json').read_text());ids=meta[split+'_episodes']
        if n_rollout is not None:ids=ids[:int(n_rollout)]
        self.source_ids=ids;self.states=torch.load(self.data_path/'states.pth',weights_only=False)[ids].float()
        raw=torch.load(self.data_path/'actions.pth',weights_only=False)[ids].float()
        self.seq_lengths=torch.load(self.data_path/'seq_lengths.pth',weights_only=False)[ids]
        stat=torch.load(self.data_path/'normalization.pth',weights_only=False)
        for key in ['action_mean','action_std','state_mean','state_std']:
            setattr(self,key,stat[key] if normalize_action else (torch.ones_like(stat[key]) if key.endswith('std') else torch.zeros_like(stat[key])))
        self.proprio_mean=self.state_mean;self.proprio_std=self.state_std
        self.actions=(raw-self.action_mean)/self.action_std
        self.proprios=(self.states-self.proprio_mean)/self.proprio_std
        self.action_dim=2;self.proprio_dim=4;self.state_dim=4
    def __len__(self):return len(self.source_ids)
    def get_seq_length(self,i):return int(self.seq_lengths[i])
    def visual(self,i,indices,color):
        path=self.data_path/'colors'/color/f'episode_{self.source_ids[i]:04d}.npy'
        raw=np.load(path,mmap_mode='r')[indices].copy()
        x=torch.from_numpy(raw).permute(0,3,1,2).float()/255
        return self.transform(x) if self.transform else x
    def get_frames(self,i,frames):
        ix=list(frames);a,b=self.pair_for(i,ix[0]);v=self.visual(i,ix,a)
        obs=dict(visual=v,visual_target=v.clone() if a==b else self.visual(i,ix,b),proprio=self.proprios[i,ix])
        return obs,self.actions[i,ix],self.states[i,ix],{}
    def __getitem__(self,i):return self.get_frames(i,range(self.get_seq_length(i)))

def load_medium_color(transform,data_path,normalize_action=True,color_domains=('default','blue','green'),
        color_pair_mode='default_only',color_seed=0,validation_color_domain=None,n_rollout=None,
        num_hist=3,num_pred=1,frameskip=5,smoke_windows=None,use_frame_files=False):
    if use_frame_files:raise ValueError('Medium color data uses per-episode mmap arrays')
    if validation_color_domain is not None:raise ValueError('Use training colors for validation')
    trajectories={k:MediumColorDataset(data_path,s,transform,color_domains,color_pair_mode,color_seed,normalize_action,n_rollout)
                  for k,s in [('train','train'),('valid','val')]}
    slices={k:TrajSlicerDataset(v,num_hist+num_pred,frameskip) for k,v in trajectories.items()}
    if smoke_windows is not None:
        for v in slices.values():v.slices=v.slices[:int(smoke_windows)]
    return slices,trajectories
