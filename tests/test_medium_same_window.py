import torch
from tests.test_medium_preparation import dataset
from scripts.medium_training import command

def test_same_window_has_color_diversity_without_target_mismatch():
 _,ds=dataset('same_window_random');d=ds['train'];d.set_epoch(1)
 pairs=[d.pair_for(0,i) for i in range(100)]
 assert all(a==b and a!='redBlock' for a,b in pairs)
 assert len(set(a for a,b in pairs))==3
 obs,actions,states,_=d.get_frames(0,[0,5,10,15]);assert torch.equal(obs['visual'],obs['visual_target'])

def test_s_commands_use_same_window_and_matched_budget():
 for name in ['S0','S7']:
  cmd=command(name,20);assert 'training.color_pair_mode=same_window_random' in cmd
  assert 'training.epochs=20' in cmd and 'training.initial_checkpoint=null' in cmd
