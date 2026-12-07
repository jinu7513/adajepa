"""Isolated release-recipe controls; never imported by existing experiments."""
from contextlib import contextmanager
import torch
from datasets.medium_color import MediumColorDataset

@contextmanager
def target_batch_statistics(encoder):
    # Cross-color targets use batch statistics without an extra running-stat update.
    modules=[m for m in encoder.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    old=[m.track_running_stats for m in modules]
    try:
        for m in modules:
            if m.training: m.track_running_stats=False
        yield
    finally:
        for m,value in zip(modules,old): m.track_running_stats=value

class ReleaseMediumDataset(MediumColorDataset):
    def get_frames(self,i,frames):
        obs,actions,states,info=super().get_frames(i,frames)
        # Original D0 and same-color variants encode once, exactly as unpaired training.
        if self.color_pair_mode != 'cross_window_random': obs.pop('visual_target')
        return obs,actions,states,info

def load_release_medium(**kwargs):
    import datasets.medium_color as module
    original=module.MediumColorDataset
    module.MediumColorDataset=ReleaseMediumDataset
    try: return module.load_medium_color(**kwargs)
    finally: module.MediumColorDataset=original
