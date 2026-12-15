"""Process-local visual skip intervention. The predictor sees the original tensor."""
import torch,inspect,textwrap
from models.visual_world_model import VWorldModel
native=VWorldModel.predict

def install(block_visual_skip=False):
    src=textwrap.dedent(inspect.getsource(native))
    marker='if self.forward_mode == "residual":'
    assert src.count(marker)==1
    src=src.replace(marker,marker+'''
        if getattr(self, "_capture_source", False):
            self._probe_source = source
        if getattr(self, "block_visual_skip", False):
            if self.concat_dim == 0:
                source = torch.cat([source[:,:,:-2].detach(),source[:,:,-2:]],2)
            else:
                d = source.shape[-1]-self.proprio_dim-self.action_dim
                source = torch.cat([source[...,:d].detach(),source[...,d:]],-1)''')
    g=native.__globals__.copy()
    exec(src,g)
    VWorldModel.predict=g['predict']
    VWorldModel.block_visual_skip=block_visual_skip
