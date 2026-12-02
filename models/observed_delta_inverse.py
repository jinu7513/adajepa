"""Action reconstruction from two real, same-color visual observations.

The 10 outputs are five consecutive normalized 2D controls, matching
TrajSlicerDataset's frameskip=5 action token exactly.
"""

import torch
from torch import nn


class ObservedDeltaInverse(nn.Module):
    def __init__(self, visual_dim=384, action_dim=10, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(visual_dim, hidden_dim), nn.ReLU(),
                                 nn.Linear(hidden_dim, action_dim))

    def forward(self, observed_visual, actions):
        if observed_visual.ndim != 4 or actions.ndim != 3:
            raise ValueError("Expected [B,T,P,D] latents and [B,T,A] actions")
        delta = observed_visual[:, 1:].mean(2) - observed_visual[:, :-1].mean(2)
        target = actions[:, :-1]
        prediction = self.net(delta)
        if prediction.shape != target.shape:
            raise ValueError("Inverse output and aligned action chunk differ")
        return 0.5 * torch.mean((prediction - target.detach()) ** 2)
