"""Random-projection Epps-Pulley Gaussianity objective on independent states.

Reference: https://github.com/rbalestr-lab/lejepa/blob/main/lejepa/univariate/epps_pulley.py
"""

import torch
import torch.nn.functional as F


def sigreg(observed_visual, projections=128, points=17, t_max=3.0, generator=None):
    if observed_visual.ndim != 4 or observed_visual.shape[0] < 4:
        raise ValueError("SIGReg needs at least four independent physical windows")
    # One state from each distinct window; never treat recolorings/time neighbors
    # of one state as independent samples.
    x = observed_visual[:, 0].mean(1).float()
    directions = F.normalize(torch.randn(x.shape[-1], projections, device=x.device,
                                         generator=generator), dim=0)
    with torch.autocast(device_type=x.device.type, enabled=False):
        projected = x @ directions
    t = torch.linspace(0, t_max, points, device=x.device)
    phi = torch.exp(-0.5 * t.square())
    weights = 2 * t_max / (points - 1) * phi
    weights[0] *= 0.5
    weights[-1] *= 0.5
    phase = projected.unsqueeze(-1) * t
    err = (phase.cos().mean(0) - phi).square() + phase.sin().mean(0).square()
    return (err * weights).sum(-1).mean() * x.shape[0]
