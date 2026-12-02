"""Direct, causal three-horizon latent prediction from one observed history."""

import copy

import torch
from torch import nn

from models.vit import generate_mask_matrix


class DirectHorizonPredictor(nn.Module):
    """Predict z_{t+1:t+3} simultaneously from history and future action queries.

    The source ViTPredictor's six transformer blocks initialize this model.
    Three observed tokens are followed by three learned query tokens. Causal
    attention ensures query k cannot access action queries for horizons > k.
    Neither real future observations nor earlier predicted z enter any query.
    """

    def __init__(self, source_predictor, *, visual_dim=384, proprio_dim=10, action_dim=10):
        super().__init__()
        self.visual_dim = int(visual_dim)
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.content_dim = self.visual_dim + self.proprio_dim
        self.token_dim = self.content_dim + self.action_dim
        self.predictor = copy.deepcopy(source_predictor)
        old_position = self.predictor.pos_embedding.detach()
        if old_position.shape != (1, 3, self.token_dim):
            raise ValueError(f"Expected one-token, 3-frame source predictor, got {old_position.shape}")
        new_position = torch.cat([old_position, old_position[:, -1:].expand(-1, 3, -1)], dim=1)
        self.predictor.pos_embedding = nn.Parameter(new_position.clone())
        for attention, _ in self.predictor.transformer.layers:
            attention.bias = generate_mask_matrix(1, 6)
        self.query_offsets = nn.Parameter(torch.zeros(1, 3, self.content_dim))
        nn.init.normal_(self.query_offsets, std=0.02)

    def forward(self, history_z, future_action_emb):
        if history_z.ndim != 4 or history_z.shape[1:] != (3, 1, self.token_dim):
            raise ValueError("history_z must have shape [batch, 3, 1, token_dim]")
        if future_action_emb.shape != (history_z.shape[0], 3, self.action_dim):
            raise ValueError("future_action_emb must have shape [batch, 3, action_dim]")
        current = history_z[:, -1, 0, :self.content_dim]
        future_content = current[:, None, :] + self.query_offsets
        queries = torch.cat([future_content, future_action_emb], dim=-1)
        tokens = torch.cat([history_z[:, :, 0], queries], dim=1)
        predicted = self.predictor(tokens)[:, 3:6]
        return predicted.unsqueeze(2)
